import pytest
from app.errors import StorageUnavailable
from app.services.document import (
    count_documents,
    get_all_document_metadata,
    get_document_metadata,
)
from unittest.mock import MagicMock, AsyncMock

async def test_get_document_metadata(mock_mongo):
    mock_mongo["document"].find_one.return_value = {"document_id": "doc123", "file_name": "test.pdf"}
    
    result = await get_document_metadata("doc123")
    
    assert result["document_id"] == "doc123"
    mock_mongo["document"].find_one.assert_called_once_with({"document_id": "doc123"}, {"_id": 0})

async def test_get_all_document_metadata(mock_mongo):
    mock_cursor = MagicMock()
    mock_cursor.sort.return_value = mock_cursor
    mock_cursor.skip.return_value = mock_cursor
    mock_cursor.limit.return_value = mock_cursor
    mock_cursor.to_list = AsyncMock(return_value=[{"document_id": "doc123"}])
    mock_mongo["document"].find.return_value = mock_cursor

    result = await get_all_document_metadata()

    assert len(result) == 1
    assert result[0]["document_id"] == "doc123"

READS = [
    lambda: get_document_metadata("doc123"),
    count_documents,
    get_all_document_metadata,
]

@pytest.mark.parametrize("read", READS)
async def test_reads_raise_without_a_collection(mocker, read):
    mocker.patch("app.services.document.document_metadata_collection", None)

    with pytest.raises(StorageUnavailable):
        await read()

@pytest.mark.parametrize("read", READS)
async def test_reads_raise_when_mongo_fails(mock_mongo, read):
    collection = mock_mongo["document"]
    for method in (collection.find_one, collection.count_documents, collection.find):
        method.side_effect = Exception("mongo down")

    with pytest.raises(StorageUnavailable):
        await read()
