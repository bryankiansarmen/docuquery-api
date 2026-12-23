import pytest
from unittest.mock import MagicMock, AsyncMock
from app.errors import StorageUnavailable
from app.services.chat import get_chat_history, save_chat_turn

@pytest.mark.asyncio
async def test_get_chat_history(mock_mongo):
    mock_cursor_instance = MagicMock()
    mock_cursor_instance.to_list = AsyncMock()
    mock_cursor_instance.to_list.return_value = [
        {"question": "newest question", "answer": "a1"},
        {"question": "oldest question", "answer": "a2"}
    ]
    mock_mongo["chat"].find = MagicMock(return_value=mock_cursor_instance)

    history = await get_chat_history("document_id", "tenant-1", "session_id")

    assert history == [
        {"question": "oldest question", "answer": "a2"},
        {"question": "newest question", "answer": "a1"}
    ]
    mock_mongo["chat"].find.assert_called_once_with(
        {"tenant_id": "tenant-1", "document_id": "document_id", "session_id": "session_id"},
        sort=[("timestamp", -1)],
        limit=10
    )

@pytest.mark.asyncio
async def test_save_chat_turn(mock_mongo):
    await save_chat_turn("doc1", "tenant-1", "sess1", "q1", "a1")

    mock_mongo["chat"].insert_one.assert_called_once()
    args, kwargs = mock_mongo["chat"].insert_one.call_args
    document = args[0]
    
    assert document["tenant_id"] == "tenant-1"
    assert document["document_id"] == "doc1"
    assert document["session_id"] == "sess1"
    assert document["question"] == "q1"
    assert document["answer"] == "a1"
    assert document["sources"] == []
    assert "timestamp" in document


async def test_save_chat_turn_stores_sources(mock_mongo):
    sources = [{"page": 3, "excerpt": "alpha"}]
    await save_chat_turn("doc1", "tenant-1", "sess1", "q1", "a1", sources=sources)

    assert mock_mongo["chat"].insert_one.call_args.args[0]["sources"] == sources


async def test_get_chat_history_without_collection_raises(mocker):
    mocker.patch("app.services.chat.chat_history_collection", None)

    with pytest.raises(StorageUnavailable):
        await get_chat_history("doc1", "tenant-1", "sess1")


async def test_get_chat_history_when_mongo_fails_raises(mock_mongo):
    mock_mongo["chat"].find.return_value.to_list = AsyncMock(side_effect=Exception("mongo down"))

    with pytest.raises(StorageUnavailable):
        await get_chat_history("doc1", "tenant-1", "sess1")
