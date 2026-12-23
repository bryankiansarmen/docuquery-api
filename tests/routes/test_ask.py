import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.errors import StorageUnavailable
from app.main import app
from app.services import answering
from app.services.answering import DocumentRef
from app.services.pinecone_vector import VectorSearchError

HEADERS = {"X-API-Key": "test-api-key"}
BODY = {"message": "Query", "document_id": "test_id"}
STORAGE_OUTAGE = {"detail": "Document storage is temporarily unavailable"}
DONE = {
    "answer": "Hello",
    "session_id": "session-1",
    "source_file": "test.pdf",
    "timestamp": "2026-01-01T00:00:00+00:00",
    "cache_type": None,
    "sources": [{"page": 3, "excerpt": "alpha"}],
}


@pytest.fixture(autouse=True)
def stored_document(mock_mongo):
    mock_mongo["document"].find_one.return_value = {"document_id": "test_id", "file_name": "test.pdf"}


@pytest.fixture
def pipeline(mocker):
    """Replace the pipeline; tests of the real one are at the end of this file."""
    async def events(*args):
        yield "delta", {"text": "Hel"}
        yield "delta", {"text": "lo"}
        yield "done", DONE

    return mocker.patch("app.routes.ask.answer_events", side_effect=events)


def pipeline_fails(pipeline, error):
    async def events(*args):
        yield "delta", {"text": "Hel"}
        raise error

    pipeline.side_effect = events


def ask(client, **fields):
    return client.post("/ask", json=BODY | fields, headers=HEADERS)


def test_ask_returns_the_done_payload(client, pipeline, mock_mongo):
    response = ask(client, session_id="session-1")

    assert (response.status_code, response.json()) == (200, DONE)
    pipeline.assert_called_once_with("Query", DocumentRef("test_id", "test.pdf"), "default", "session-1")
    assert mock_mongo["document"].find_one.await_args.args[0] == {
        "document_id": "test_id", "user_id": "default",
    }


def test_ask_creates_a_session_id_when_none_is_given(client, pipeline):
    ask(client)
    ask(client)

    first, second = (call.args[3] for call in pipeline.call_args_list)
    assert first and second and first != second


def test_ask_body_schema_is_the_question_itself(client):
    spec = client.get("/openapi.json").json()
    schema = spec["paths"]["/ask"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    assert schema == {"$ref": "#/components/schemas/Question"}


def test_ask_unknown_document(client, pipeline, mock_mongo):
    mock_mongo["document"].find_one.return_value = None

    response = ask(client, document_id="doc_123")

    assert response.status_code == 400
    assert response.json()["detail"] == "Document not found. Please upload the document first."
    pipeline.assert_not_called()


def test_ask_without_document_id_uses_the_active_document(client, pipeline, mock_redis):
    mock_redis.get.return_value = json.dumps({"file_name": "active.pdf", "document_id": "active_id"})

    response = ask(client, document_id="")

    assert response.status_code == 200
    assert pipeline.call_args.args[1] == DocumentRef("active_id", "active.pdf")
    mock_redis.get.assert_called_once_with("active_document:default")


def test_ask_without_any_active_document(client, pipeline, mock_redis):
    mock_redis.get.return_value = None

    response = ask(client, document_id="")

    assert response.status_code == 400
    assert response.json()["detail"] == "No document uploaded yet. Please upload a PDF first."
    pipeline.assert_not_called()


def test_ask_without_document_id_when_redis_call_fails_returns_503(client, pipeline, mock_redis):
    mock_redis.get.side_effect = Exception("redis down")

    response = ask(client, document_id="")

    assert (response.status_code, response.json()) == (503, STORAGE_OUTAGE)


def test_ask_without_document_id_when_redis_is_missing_returns_503(client, pipeline, mocker):
    mocker.patch("app.services.cache.redis_client", None)

    response = ask(client, document_id="")

    assert (response.status_code, response.json()) == (503, STORAGE_OUTAGE)


def test_ask_returns_503_when_search_fails(client, pipeline):
    pipeline_fails(pipeline, VectorSearchError("secret detail"))

    response = ask(client)

    assert response.status_code == 503
    assert response.json() == {"detail": "Document search is temporarily unavailable"}


def test_ask_returns_503_when_storage_fails(client, pipeline):
    pipeline_fails(pipeline, StorageUnavailable("secret detail"))

    response = ask(client)

    assert (response.status_code, response.json()) == (503, STORAGE_OUTAGE)


def test_ask_hides_unexpected_errors(client, pipeline):
    pipeline_fails(pipeline, RuntimeError("secret detail"))

    response = ask(client)

    assert (response.status_code, response.json()) == (500, {"detail": "Internal server error"})


def test_ask_rejects_oversized_question(client):
    assert ask(client, message="x" * 4001).status_code == 422


def test_ask_checks_the_api_key_before_looking_up_the_document(client, mock_mongo):
    response = client.post("/ask", json=BODY)

    assert response.status_code == 401
    mock_mongo["document"].find_one.assert_not_awaited()


# The tests below run the real pipeline and fake only the outermost clients, so
# modules that disagree about a data shape fail here.

SOURCES = [{"page": 3, "excerpt": "Ana is the CEO."}]


@pytest.fixture
def services(mocker, mock_mongo, mock_redis, mock_pinecone, mock_chat_client, mock_embedding_client):
    """Working in-memory versions of the outermost clients."""
    services = MagicMock(
        turns=[], cached={}, semantic_hits=[],
        embed=mock_embedding_client.embeddings.create, create=mock_chat_client.chat.completions.create,
    )

    # Mongo returns the newest turns first, as get_chat_history asks it to.
    chat = mock_mongo["chat"]
    chat.insert_one.side_effect = services.turns.append
    chat.find.return_value.to_list = AsyncMock(side_effect=lambda length: services.turns[::-1][:length])

    mock_redis.get.side_effect = services.cached.get
    mock_redis.setex.side_effect = lambda key, ttl, value: services.cached.update({key: value})

    services.embed.return_value.data = [MagicMock(index=0, embedding=[0.1] * 1024)]
    mock_pinecone.embed_sparse.return_value = [{"indices": [1], "values": [0.5]}]
    mock_pinecone.search.side_effect = lambda namespace, *args: (
        services.semantic_hits if "semantic_cache" in namespace
        else [{"_id": "chunk-1", "document_id": "test_id"}]
    )
    mock_pinecone.fetch.return_value = {
        "chunk-1": {"text": "Ana is\nthe CEO.", "document_id": "test_id", "page": 3.0},
    }
    mock_pinecone.upsert.side_effect = lambda namespace, docs: services.semantic_hits.extend(
        {**doc, "_score": 1.0} for doc in docs
    )

    def reply(**kwargs):
        stream = MagicMock()
        stream.__aenter__.return_value = stream
        stream.__aiter__.return_value = [
            MagicMock(choices=[MagicMock(delta=MagicMock(content=text))]) for text in ("An", "a")
        ]
        return stream

    services.create.side_effect = reply
    return services


async def ask_for_real(**fields):
    # Unlike TestClient, this shares the test's event loop, so the background
    # cache writes can be awaited.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/ask", json=BODY | fields, headers=HEADERS)
    await asyncio.gather(*answering._background_tasks)
    return response


async def test_real_pipeline_answers_then_serves_the_exact_cache(services):
    first = await ask_for_real()

    assert first.status_code == 200
    data = first.json()
    assert (data["answer"], data["cache_type"], data["sources"]) == ("Ana", None, SOURCES)
    assert data["source_file"] == "test.pdf"
    assert services.embed.call_count == 1
    assert "[Page 3]" in services.create.await_args.kwargs["messages"][1]["content"]
    assert services.turns[0]["sources"] == SOURCES

    services.turns.clear()  # a new conversation
    second = (await ask_for_real()).json()

    assert (second["answer"], second["cache_type"], second["sources"]) == ("Ana", "exact", SOURCES)
    assert services.embed.call_count == 1
    assert services.create.await_count == 1
    assert services.turns[0]["sources"] == SOURCES


async def test_real_pipeline_serves_the_semantic_cache(services):
    await ask_for_real()
    services.turns.clear()
    services.cached.clear()

    data = (await ask_for_real(message="Reworded query")).json()

    assert (data["answer"], data["cache_type"], data["sources"]) == ("Ana", "semantic_question", SOURCES)
    assert data["source_file"] == "test.pdf"
    assert services.create.await_count == 1


async def test_real_pipeline_follow_up_uses_the_latest_turn(services):
    await ask_for_real(message="First")
    await ask_for_real(message="Second")
    cached = dict(services.cached)

    data = (await ask_for_real(message="Third")).json()

    assert (data["answer"], data["cache_type"]) == ("Ana", None)
    assert services.embed.call_args.kwargs["input"] == ["Second\nThird"]
    assert services.embed.call_count == 3
    assert services.cached == cached
    prompt = services.create.await_args.kwargs["messages"][1]["content"]
    assert prompt.index("User: First") < prompt.index("User: Second") < prompt.index("Question: Third")


async def test_real_pipeline_returns_503_when_history_cannot_be_read(services, mock_mongo):
    mock_mongo["chat"].find.return_value.to_list.side_effect = Exception("mongo down")

    response = await ask_for_real()

    assert (response.status_code, response.json()) == (503, STORAGE_OUTAGE)
    services.create.assert_not_awaited()


async def test_real_pipeline_returns_503_without_a_history_collection(services, mocker):
    mocker.patch("app.services.chat.chat_history_collection", None)

    response = await ask_for_real()

    assert (response.status_code, response.json()) == (503, STORAGE_OUTAGE)
