import hashlib
import json

import pytest
from datetime import datetime, timezone
from app.errors import StorageUnavailable
from app.services.cache import (
    create_answer_key, get_answer_cache, save_answer_cache,
    get_document_metadata, save_document_metadata, get_active_document
)

def test_create_answer_key():
    question = "What is this?"
    document_id = "doc-1"

    key = create_answer_key(question, document_id)

    assert isinstance(key, str)
    assert len(key) == 64
    # A revised document gets a different id, so it cannot reuse old answers.
    assert key != create_answer_key(question, "doc-2")


def test_create_answer_key_is_versioned_and_tenant_scoped():
    expected = hashlib.sha256(
        json.dumps(["v2", "org-1", "doc-1", "What is this?"]).encode()
    ).hexdigest()

    assert create_answer_key("What is this?", "doc-1", "org-1") == expected
    assert create_answer_key("What is this?", "doc-1", "org-2") != expected
    assert create_answer_key("q", "doc-1") == create_answer_key("q", "doc-1", "default")


def test_create_answer_key_keeps_field_boundaries():
    assert create_answer_key("ab", "c") != create_answer_key("a", "bc")


def test_get_answer_cache_hit(mock_redis):
    value = {"answer": "cached answer", "sources": [{"page": 2, "excerpt": "x"}]}
    mock_redis.get.return_value = json.dumps(value)

    result = get_answer_cache("test_key")

    assert result == value
    mock_redis.get.assert_called_once_with("test_key")


def test_get_answer_cache_miss(mock_redis):
    mock_redis.get.return_value = None

    result = get_answer_cache("test_key")

    assert result is None


@pytest.mark.parametrize("stored", [
    "not json",
    '"cached answer"',
    "[1]",
    '{"sources": []}',
    '{"answer": 5, "sources": []}',
    '{"answer": "a"}',
    '{"answer": "a", "sources": "x"}',
    '{"answer": "a", "sources": ["x"]}',
])
def test_get_answer_cache_treats_malformed_values_as_a_miss(mock_redis, stored):
    mock_redis.get.return_value = stored

    assert get_answer_cache("test_key") is None


def test_get_answer_cache_outage_is_a_miss(mock_redis):
    mock_redis.get.side_effect = ConnectionError("down")

    assert get_answer_cache("test_key") is None


def test_save_answer_cache(mock_redis):
    value = {"answer": "new answer", "sources": []}

    save_answer_cache("test_key", value)

    mock_redis.setex.assert_called_once_with("test_key", 3600, json.dumps(value))


def test_document_metadata_operations(mock_redis):
    mock_redis.get.return_value = json.dumps({"document_id": "123", "page_count": 5})

    result = get_document_metadata("123")
    save_document_metadata("123", {"document_id": "123", "page_count": 5})

    assert result["page_count"] == 5
    assert mock_redis.set.call_count == 2

def test_document_metadata_operations_tenant_scoped(mock_redis):
    mock_redis.get.return_value = None

    get_document_metadata("123", tenant_id="org-1")
    save_document_metadata("123", {"document_id": "123"}, tenant_id="org-1")

    mock_redis.get.assert_called_once_with("document:org-1:123")
    set_keys = [call.args[0] for call in mock_redis.set.call_args_list]
    assert set_keys == ["document:org-1:123", "active_document:org-1"]

def test_save_document_metadata_handles_datetimes(mock_redis):
    meta = {
        "document_id": "123",
        "uploaded_at": datetime.now(timezone.utc),
    }
    # Must not raise on serialization of datetime values.
    save_document_metadata("123", meta, tenant_id="org-1")

    for call in mock_redis.set.call_args_list:
        stored = json.loads(call.args[1])
        assert stored["document_id"] == "123"
        assert "uploaded_at" in stored

def test_get_active_document_hit(mock_redis):
    mock_redis.get.return_value = json.dumps({"document_id": "active-123", "page_count": 10})

    result = get_active_document()

    assert result["document_id"] == "active-123"
    assert result["page_count"] == 10
    mock_redis.get.assert_called_once_with("active_document:default")

def test_get_active_document_miss(mock_redis):
    mock_redis.get.return_value = None

    result = get_active_document()

    assert result is None
    mock_redis.get.assert_called_once_with("active_document:default")


def test_get_active_document_without_redis_raises(mocker):
    mocker.patch("app.services.cache.redis_client", None)

    with pytest.raises(StorageUnavailable):
        get_active_document()


def test_get_active_document_when_redis_fails_raises(mock_redis):
    mock_redis.get.side_effect = Exception("redis down")

    with pytest.raises(StorageUnavailable):
        get_active_document()
