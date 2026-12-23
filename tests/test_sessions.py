from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

HEADERS = {"X-API-Key": "test-api-key", "X-Tenant-Id": "tenant-1"}


def _seed_document_metadata(mock_mongo, file_name: str = "report.pdf"):
    metadata = {
        "document_id": "doc-1",
        "file_name": file_name,
        "uploaded_at": "2025-01-01T00:00:00Z",
        "chunk_count": 10,
        "page_count": 3,
        "user_id": "tenant-1",
    }
    mock_mongo["document"].find_one = AsyncMock(return_value=metadata)


def test_list_sessions_returns_grouped_sessions(mock_mongo):
    _seed_document_metadata(mock_mongo)

    grouped = [
        {
            "_id": "session-1",
            "title": "What is the summary?",
            "message_count": 4,
            "updated_at": "2025-01-02T00:00:00Z",
        }
    ]
    agg_cursor = AsyncMock()
    agg_cursor.to_list = AsyncMock(return_value=grouped)
    mock_mongo["chat"].aggregate.return_value = agg_cursor

    resp = client.get("/sessions", params={"document_id": "doc-1"}, headers=HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert body["document_id"] == "doc-1"
    assert body["sessions"][0]["session_id"] == "session-1"
    assert body["sessions"][0]["title"] == "What is the summary?"
    assert body["sessions"][0]["message_count"] == 4

    pipeline = mock_mongo["chat"].aggregate.call_args.args[0]
    # Oldest first so the title is the question that opened the session.
    assert pipeline[1] == {"$sort": {"timestamp": 1}}
    group = pipeline[2]["$group"]
    assert group["title"] == {"$first": "$question"}
    # Each turn stores a question and an answer.
    assert group["message_count"] == {"$sum": 2}
    assert group["updated_at"] == {"$last": "$timestamp"}


def test_list_sessions_document_not_found(mock_mongo):
    mock_mongo["document"].find_one = AsyncMock(return_value=None)

    resp = client.get("/sessions", params={"document_id": "missing"}, headers=HEADERS)

    assert resp.status_code == 404


def test_session_messages_returns_turns(mock_mongo):
    _seed_document_metadata(mock_mongo)

    turns = [
        {
            "question": "Hello",
            "answer": "Hi there",
            "timestamp": "2025-01-02T00:00:00Z",
        },
        {
            "question": "Second",
            "answer": "Second answer",
            "sources": [{"page": 3, "excerpt": "alpha"}],
            "timestamp": "2025-01-02T00:00:01Z",
        },
    ]
    mock_mongo["chat"].find.return_value.to_list = AsyncMock(return_value=turns)

    resp = client.get(
        "/sessions/session-1",
        params={"document_id": "doc-1"},
        headers=HEADERS,
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"] == "session-1"
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert body["messages"][0]["content"] == "Hello"
    # Turns stored before sources existed have none.
    assert body["messages"][1]["sources"] == []
    assert body["messages"][3]["sources"] == [{"page": 3, "excerpt": "alpha"}]

    # Chat history is scoped to both the tenant and the document, so two
    # tenants with the same filename cannot read each other's conversations.
    query = mock_mongo["chat"].find.call_args.args[0]
    assert query["tenant_id"] == "tenant-1"
    assert query["document_id"] == "doc-1"


def test_session_messages_document_not_found(mock_mongo):
    mock_mongo["document"].find_one = AsyncMock(return_value=None)

    resp = client.get(
        "/sessions/session-1",
        params={"document_id": "missing"},
        headers=HEADERS,
    )

    assert resp.status_code == 404


OUTAGE = {"detail": "Document storage is temporarily unavailable"}
SESSION_PATHS = ["/sessions", "/sessions/session-1"]


@pytest.mark.parametrize("path", SESSION_PATHS)
def test_sessions_without_chat_collection_returns_503(mocker, mock_mongo, path):
    _seed_document_metadata(mock_mongo)
    mocker.patch("app.services.chat.chat_history_collection", None)

    resp = client.get(path, params={"document_id": "doc-1"}, headers=HEADERS)

    assert (resp.status_code, resp.json()) == (503, OUTAGE)


@pytest.mark.parametrize("path", SESSION_PATHS)
def test_sessions_when_mongo_call_fails_returns_503(mock_mongo, path):
    _seed_document_metadata(mock_mongo)
    mock_mongo["chat"].aggregate.side_effect = Exception("mongo down")
    mock_mongo["chat"].find.side_effect = Exception("mongo down")

    resp = client.get(path, params={"document_id": "doc-1"}, headers=HEADERS)

    assert (resp.status_code, resp.json()) == (503, OUTAGE)


def test_absent_session_still_returns_no_messages(mock_mongo):
    _seed_document_metadata(mock_mongo)
    mock_mongo["chat"].find.return_value.to_list = AsyncMock(return_value=[])

    resp = client.get("/sessions/nope", params={"document_id": "doc-1"}, headers=HEADERS)

    assert resp.status_code == 200
    assert resp.json()["messages"] == []
