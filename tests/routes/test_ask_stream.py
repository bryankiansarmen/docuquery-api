import asyncio
import json
from unittest.mock import MagicMock

import pytest

from app.errors import StorageUnavailable
from app.main import app
from app.services.answering import DocumentRef
from app.services.pinecone_vector import VectorSearchError
from model_chunks import model_chunk, model_reply

KEY = {"X-API-Key": "test-api-key"}
BODY = {"message": "Query", "document_id": "test_id"}
DONE = {
    "answer": "Hi",
    "session_id": "session-1",
    "source_file": "test.pdf",
    "timestamp": "2026-01-01T00:00:00+00:00",
    "cache_type": None,
    "sources": [{"page": 3, "excerpt": "alpha"}],
}
GENERIC_FAILURE = "The answer could not be completed. Please try again."

pytestmark = pytest.mark.usefixtures("stored_document")


@pytest.fixture
def pipeline(mocker):
    """Replace the pipeline; tests of the real one are at the end of this file."""
    async def events(*args):
        yield "delta", {"text": "Hi"}
        yield "done", DONE

    return mocker.patch("app.routes.ask.answer_events", side_effect=events)


def pipeline_fails(pipeline, error):
    async def events(*args):
        yield "delta", {"text": "Hi"}
        raise error

    pipeline.side_effect = events


def read_events(text):
    """Split a stream into (event, data) pairs."""
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def ask(client, headers=KEY, **fields):
    return client.post("/ask/stream", json=BODY | fields, headers=headers)


def test_stream_sends_deltas_then_done(client, pipeline):
    response = ask(client, session_id="session-1")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'event: delta\ndata: {"text": "Hi"}\n\n'
        f"event: done\ndata: {json.dumps(DONE)}\n\n"
    )
    pipeline.assert_called_once_with("Query", DocumentRef("test_id", "test.pdf"), "default", "session-1")


def test_stream_creates_a_session_id_when_none_is_given(client, pipeline):
    ask(client)
    ask(client)

    first, second = (call.args[3] for call in pipeline.call_args_list)
    assert first and second and first != second


@pytest.mark.parametrize("error,detail", [
    (VectorSearchError("secret"), "Document search is temporarily unavailable"),
    (StorageUnavailable("secret"), "Document storage is temporarily unavailable"),
    (RuntimeError("secret"), GENERIC_FAILURE),
])
def test_stream_reports_failures_as_events(client, pipeline, error, detail):
    pipeline_fails(pipeline, error)

    response = ask(client)

    assert response.status_code == 200
    assert read_events(response.text) == [("delta", {"text": "Hi"}), ("error", {"detail": detail})]
    assert "secret" not in response.text


def test_stream_unknown_document_is_a_plain_400(client, pipeline, mock_mongo):
    mock_mongo["document"].find_one.return_value = None

    response = ask(client, document_id="doc_123")

    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"detail": "Document not found. Please upload the document first."}
    pipeline.assert_not_called()


def test_stream_storage_failure_before_it_opens_is_a_plain_503(client, pipeline, mock_mongo):
    mock_mongo["document"].find_one.side_effect = Exception("mongo down")

    response = ask(client)

    assert (response.status_code, response.json()) == (503, {"detail": "Document storage is temporarily unavailable"})
    pipeline.assert_not_called()


@pytest.mark.parametrize("headers,fields,status", [
    ({}, {}, 401),
    ({"X-API-Key": "wrong"}, {}, 403),
    (KEY, {"message": "x" * 4001}, 422),
])
def test_stream_rejects_bad_requests_with_plain_json(client, pipeline, headers, fields, status):
    response = ask(client, headers=headers, **fields)

    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    pipeline.assert_not_called()


def test_stream_allows_thirty_requests_a_minute(client, pipeline, mock_redis):
    mock_redis.eval.return_value = 30
    assert ask(client).status_code == 200

    mock_redis.eval.return_value = 31
    assert ask(client).status_code == 429


def test_stream_body_schema_is_the_question_itself(client):
    spec = client.get("/openapi.json").json()
    schema = spec["paths"]["/ask/stream"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    assert schema == {"$ref": "#/components/schemas/Question"}


async def disconnect_after_first_delta():
    """Call the endpoint over ASGI, as uvicorn does, and leave after one delta.

    Returns everything the server sent.
    """
    gone = asyncio.Event()
    requests = [{"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}]
    sent = []

    async def receive():
        if requests:
            return requests.pop()
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if b"event: delta" in message.get("body", b""):
            gone.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ask/stream",
        "raw_path": b"/ask/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"x-api-key", b"test-api-key")],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    return b"".join(message.get("body", b"") for message in sent).decode()


@pytest.mark.parametrize("model_is_slow", [True, False], ids=["slow model", "slow client"])
async def test_stream_closes_the_pipeline_when_the_client_leaves(pipeline, model_is_slow):
    closed = []

    async def events(*args):
        try:
            yield "delta", {"text": "Hi"}
            if model_is_slow:
                await asyncio.Event().wait()
            # Otherwise the pipeline runs ahead and is left paused between events.
            while True:
                yield "delta", {"text": "more"}
        finally:
            closed.append(True)

    # Holding the generator stops garbage collection from closing it for us.
    generators = []
    pipeline.side_effect = lambda *args: generators.append(events()) or generators[-1]

    text = await disconnect_after_first_delta()

    assert closed == [True]
    assert "event: done" not in text and "event: error" not in text


# The tests below run the real pipeline and fake only the outermost clients.


def model_stream(services, *texts, then=None, finish_reason="stop"):
    """Make the model send ``texts``, then finish or raise or wait on ``then``."""
    async def chunks():
        if then is None:
            for chunk in model_reply(*texts, finish_reason=finish_reason):
                yield chunk
            return
        for text in texts:
            yield model_chunk(text)
        await then()

    stream = MagicMock()
    stream.__aenter__.return_value = stream
    stream.__aiter__.side_effect = chunks
    services.create.side_effect = None
    services.create.return_value = stream
    return stream


async def ask_for_real(services):
    response = await services.post("/ask/stream", BODY, KEY)
    assert response.status_code == 200
    return read_events(response.text)


async def test_real_pipeline_streams_the_answer_and_saves_it(services):
    events = await ask_for_real(services)

    assert [event for event, _ in events] == ["delta", "delta", "done"]
    assert [data["text"] for _, data in events[:2]] == ["An", "a"]
    done = events[-1][1]
    assert (done["answer"], done["source_file"]) == ("Ana", "test.pdf")
    assert done["sources"] == [{"page": 3, "excerpt": "Ana is the CEO."}]
    assert services.turns[0]["answer"] == "Ana"
    assert services.cached


async def test_real_pipeline_model_failure_halfway_saves_nothing(services):
    async def fail():
        raise RuntimeError("secret")

    model_stream(services, "An", then=fail)

    events = await ask_for_real(services)

    assert events == [("delta", {"text": "An"}), ("error", {"detail": GENERIC_FAILURE})]
    assert (services.turns, services.cached, services.semantic_hits) == ([], {}, [])


async def test_real_pipeline_blank_answer_ends_in_an_error(services):
    model_stream(services, " ", "\n")

    events = await ask_for_real(services)

    assert [event for event, _ in events] == ["delta", "delta", "error"]
    assert (services.turns, services.cached, services.semantic_hits) == ([], {}, [])


async def test_real_pipeline_cut_off_answer_is_saved_with_a_note_but_not_cached(services):
    model_stream(services, "An", "a", finish_reason="length")

    events = await ask_for_real(services)

    note = "\n\n_This answer was cut short because it reached the length limit._"
    assert [data.get("text") for _, data in events] == ["An", "a", note, None]
    assert events[-1][0] == "done" and events[-1][1]["answer"] == "Ana" + note
    assert services.turns[0]["answer"] == "Ana" + note
    assert (services.cached, services.semantic_hits) == ({}, [])


@pytest.mark.parametrize("finish_reason", [None, "error", "content_filter"])
async def test_real_pipeline_unfinished_answer_ends_in_an_error(services, finish_reason):
    model_stream(services, "An", finish_reason=finish_reason)

    events = await ask_for_real(services)

    assert events == [("delta", {"text": "An"}), ("error", {"detail": GENERIC_FAILURE})]
    assert (services.turns, services.cached, services.semantic_hits) == ([], {}, [])


async def test_real_pipeline_deadline_ends_in_an_error(services, mocker):
    mocker.patch("app.services.llm.ANSWER_DEADLINE_SECONDS", 0.05)
    stream = model_stream(services, "An", then=asyncio.Event().wait)

    events = await ask_for_real(services)

    assert events == [("delta", {"text": "An"}), ("error", {"detail": GENERIC_FAILURE})]
    stream.__aexit__.assert_awaited_once()
    assert (services.turns, services.cached, services.semantic_hits) == ([], {}, [])


async def test_real_pipeline_unreadable_history_is_an_error_event(services, mock_mongo):
    mock_mongo["chat"].find.return_value.to_list.side_effect = Exception("mongo down")

    events = await ask_for_real(services)

    assert events == [("error", {"detail": "Document storage is temporarily unavailable"})]
    services.create.assert_not_awaited()


async def test_real_pipeline_closes_the_model_stream_when_the_client_leaves(services):
    stream = model_stream(services, "An", then=asyncio.Event().wait)

    await disconnect_after_first_delta()

    stream.__aexit__.assert_awaited_once()
    assert (services.turns, services.cached, services.semantic_hits) == ([], {}, [])
