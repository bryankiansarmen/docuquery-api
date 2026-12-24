import json
from unittest.mock import MagicMock

import pytest

from app.errors import StorageUnavailable
from app.services.stream import publish_upload_job, create_consumer_group, get_job_status, save_job_status, STREAM_KEY, CONSUMER_GROUP

def test_publish_upload_job(mock_redis):
    document_id = "test-doc"
    file_name = "test.pdf"
    file_bytes = b"%PDF-1.4 fake pdf"

    job_id = publish_upload_job(document_id, file_name, file_bytes)

    assert job_id is not None
    mock_redis.xadd.assert_called_once()
    args = mock_redis.xadd.call_args[0]
    assert args[0] == STREAM_KEY
    assert args[1]["document_id"] == document_id
    assert args[1]["job_id"] == job_id
    # file bytes travel in the job payload (cross-host safe)
    import base64
    assert base64.b64decode(args[1]["file_bytes"]) == file_bytes

    # A pending status is written immediately so status polls never 404.
    mock_redis.setex.assert_called_once()
    status_args = mock_redis.setex.call_args[0]
    assert status_args[0] == f"job:{job_id}"
    assert json.loads(status_args[2])["status"] == "pending"

def test_publish_upload_job_records_tenant(mock_redis):
    job_id = publish_upload_job("doc", "test.pdf", b"%PDF", "org-1")

    status_args = mock_redis.setex.call_args[0]
    assert json.loads(status_args[2])["tenant_id"] == "org-1"

def test_create_consumer_group_new(mock_redis):
    create_consumer_group()
    mock_redis.xgroup_create.assert_called_once_with(STREAM_KEY, CONSUMER_GROUP, id="0", mkstream=True)

def test_create_consumer_group_exists(mock_redis, mocker):
    mock_redis.xgroup_create.side_effect = Exception("BUSYGROUP Consumer Group name already exists")
    mock_logger = mocker.patch("app.services.stream.logger")
    
    create_consumer_group()
    
    mock_logger.info.assert_called_with(f"Consumer group {CONSUMER_GROUP} already exists")

def test_save_and_get_job_status(mock_redis):
    job_id = "job-123"
    status = "completed"
    message = "Done"
    
    save_job_status(job_id, status, message)
    
    mock_redis.setex.assert_called_once()
    args = mock_redis.setex.call_args[0]
    assert args[0] == f"job:{job_id}"
    
    saved_data = json.loads(args[2])
    mock_redis.get.return_value = json.dumps(saved_data)
    
    retrieved = get_job_status(job_id)
    assert retrieved["status"] == status
    assert retrieved["message"] == message

def test_status_is_written_before_the_job_is_queued(mock_redis):
    publish_upload_job("doc", "test.pdf", b"%PDF")

    calls = [name for name, _, _ in mock_redis.method_calls]
    assert calls.index("setex") < calls.index("xadd")

def test_job_is_not_queued_when_the_status_write_fails(mock_redis):
    mock_redis.setex.side_effect = Exception("redis down")

    with pytest.raises(StorageUnavailable):
        publish_upload_job("doc", "test.pdf", b"%PDF")

    mock_redis.xadd.assert_not_called()

def test_publish_raises_when_queueing_fails_and_status_expires(mock_redis):
    mock_redis.xadd.side_effect = Exception("redis down")

    with pytest.raises(StorageUnavailable):
        publish_upload_job("doc", "test.pdf", b"%PDF")

    # The client never learns this job id, so the status must expire on its own.
    assert mock_redis.setex.call_args.args[1] == 86400
