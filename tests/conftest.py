import asyncio
import httpx
import pytest
from unittest.mock import MagicMock, AsyncMock
from fastapi.testclient import TestClient

import os
import sys
import tempfile

os.environ["APP_API_KEY"] = "test-api-key"
os.environ["PINECONE_NAMESPACE_PREFIX"] = "pc_sparse_v0_test_"
os.environ["PINECONE_API_KEY"] = "test-pinecone-key"
os.environ["PINECONE_INDEX_HOST"] = "test.svc.use1.pinecone.io"
os.environ["OPENROUTER_API_KEY"] = "test-openrouter-key"
os.environ["OPENROUTER_CHAT_MODEL"] = "deepseek/deepseek-chat"
os.environ["OPENROUTER_EMBEDDING_MODEL"] = "baai/bge-m3"

# app loads the developer's .env on import, and load_dotenv never overrides a
# variable that is already set, so these blanks keep real services out of tests.
for _name in (
    "MONGO_URL", "MONGO_USERNAME", "MONGO_PASSWORD", "REDIS_HOST", "REDIS_PASSWORD",
    "APP_API_KEYS", "CORS_ORIGINS",
):
    os.environ[_name] = ""
os.environ["REDIS_PORT"] = "6379"  # parsed as a number, so it cannot be blank
os.environ["WORKER_IN_PROCESS"] = "false"
os.environ["LOG_DIR"] = tempfile.mkdtemp()

sys.modules['redis'] = MagicMock()
sys.modules['motor'] = MagicMock()
sys.modules['motor.motor_asyncio'] = MagicMock()


from app.main import app
from app.clients import openrouter as openrouter_mod
from app.services import answering

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture(autouse=True, scope="function")
def mock_redis(mocker):
    mock_redis_client = MagicMock()
    mock_redis_client.get.return_value = None
    mock_redis_client.incr.return_value = 1
    mock_redis_client.expire.return_value = True
    mock_redis_client.eval.return_value = 1

    mocker.patch("app.db.redis.redis_client", mock_redis_client)
    mocker.patch("app.rate_limit.redis_client", mock_redis_client)
    mocker.patch("app.services.cache.redis_client", mock_redis_client)
    mocker.patch("app.services.stream.redis_client", mock_redis_client)
    
    return mock_redis_client

@pytest.fixture(autouse=True, scope="function")
def mock_mongo(mocker):
    mock_chat_collection = MagicMock()
    mock_doc_collection = MagicMock()
    
# Mock async methods specifically
    mock_chat_collection.insert_one = AsyncMock()
    mock_chat_collection.find_one = AsyncMock()
    mock_chat_collection.delete_one = AsyncMock()

    mock_doc_collection.update_one = AsyncMock()
    # Default find_one to None (docs lookups miss unless a test sets a value).
    mock_doc_collection.find_one = AsyncMock(return_value=None)
    mock_doc_collection.count_documents = AsyncMock(return_value=0)
    mock_doc_collection.delete_one = AsyncMock()
    
    mocker.patch("app.services.chat.chat_history_collection", mock_chat_collection)
    mocker.patch("app.services.document.document_metadata_collection", mock_doc_collection)

    return {
        "chat": mock_chat_collection,
        "document": mock_doc_collection
    }

@pytest.fixture(autouse=True, scope="function")
def mock_pinecone(mocker):
    """Keep tests offline: no test may call the live Pinecone control plane."""
    index = MagicMock()
    index.search.return_value = []
    index.fetch.return_value = {}
    index.embed_sparse.return_value = []
    mocker.patch("app.services.pinecone_vector.get_index", return_value=index)
    return index


@pytest.fixture(autouse=True, scope="function")
def mock_chat_client(mocker):
    """The chat client is async; tests set the stream ``create`` returns."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock()
    mocker.patch.object(openrouter_mod, "openrouter_client", mock_client)
    return mock_client


@pytest.fixture(autouse=True, scope="function")
def mock_embedding_client(mocker):
    mock_client = MagicMock()
    mock_embed = MagicMock()
    mock_embed.data = [MagicMock(index=0, embedding=[0.1, 0.2, 0.3])]
    mock_client.embeddings.create.return_value = mock_embed
    mocker.patch.object(openrouter_mod, "_embedding_client", mock_client)
    return mock_client


@pytest.fixture
def stored_document(mock_mongo):
    mock_mongo["document"].find_one.return_value = {"document_id": "test_id", "file_name": "test.pdf"}


async def post_for_real(path, body, headers):
    # Unlike TestClient, this shares the test's event loop, so the background
    # cache writes can be awaited.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(path, json=body, headers=headers)
    await asyncio.gather(*answering._background_tasks)
    return response


@pytest.fixture
def services(mocker, mock_mongo, mock_redis, mock_pinecone, mock_chat_client, mock_embedding_client):
    """Working in-memory versions of the outermost clients."""
    services = MagicMock(
        turns=[], cached={}, semantic_hits=[], post=post_for_real,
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
