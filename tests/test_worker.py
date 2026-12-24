import base64
import threading
from unittest.mock import MagicMock

import pytest

from app import worker
from app.models.schemas import JobStatus
from app.services.pdf import UnreadablePdf


def _pending(message_id, consumer):
    return {"message_id": message_id, "consumer": consumer}


def test_reclaim_claims_only_other_consumers(mocker):
    redis = MagicMock()
    redis.xpending_range.return_value = [
        _pending("1-0", "worker_crashed"),
        _pending("2-0", worker.CONSUMER_NAME),
    ]
    redis.xclaim.return_value = [("1-0", {"job_id": "j1"})]
    mocker.patch.object(worker, "redis_client", redis)

    claimed = worker.reclaim_pending()

    assert claimed == [("1-0", {"job_id": "j1"})]
    # The live consumer's own in-flight entry must not be claimed again.
    assert redis.xclaim.call_args.args[4] == ["1-0"]


def test_reclaim_pages_through_pending(mocker):
    redis = MagicMock()
    first = [_pending(f"{i}-0", "worker_crashed") for i in range(100)]
    second = [_pending(f"{i}-0", "worker_crashed") for i in range(100, 102)]
    redis.xpending_range.side_effect = [first, second]
    redis.xclaim.return_value = []
    mocker.patch.object(worker, "redis_client", redis)

    worker.reclaim_pending()

    assert redis.xpending_range.call_count == 2
    assert len(redis.xclaim.call_args.args[4]) == 102
    # The second page starts strictly after the first page's last id.
    assert redis.xpending_range.call_args_list[1].kwargs["min"] == "(99-0"


def test_reclaim_pages_past_a_page_of_own_entries(mocker):
    redis = MagicMock()
    own = [_pending(f"{i}-0", worker.CONSUMER_NAME) for i in range(100)]
    other = [_pending("200-0", "worker_crashed")]
    redis.xpending_range.side_effect = [own, other]
    redis.xclaim.return_value = [("200-0", {"job_id": "j2"})]
    mocker.patch.object(worker, "redis_client", redis)

    claimed = worker.reclaim_pending()

    assert claimed == [("200-0", {"job_id": "j2"})]
    # Paging must advance from the raw page, not the (empty) filtered list.
    assert redis.xpending_range.call_args_list[1].kwargs["min"] == "(99-0"


def test_reclaim_returns_empty_when_redis_fails(mocker):
    redis = MagicMock()
    redis.xpending_range.side_effect = Exception("down")
    mocker.patch.object(worker, "redis_client", redis)

    assert worker.reclaim_pending() == []


def test_process_job_marks_failed_and_acknowledges_after_retries(mocker):
    mocker.patch.object(worker, "MAX_ATTEMPTS", 2)
    mocker.patch.object(worker, "time").sleep
    save_status = mocker.patch.object(worker, "save_job_status")
    acknowledge = mocker.patch.object(worker, "_acknowledge")
    mocker.patch.object(
        worker, "extract_pages_from_pdf", side_effect=ValueError("bad pdf")
    )
    data = {
        "job_id": "j1",
        "file_name": "broken.pdf",
        "document_id": "d1",
        "file_bytes": base64.b64encode(b"not a pdf").decode(),
    }

    result = worker.process_job("1-0", data)

    assert result is False
    acknowledge.assert_called_once_with("1-0")
    statuses = [call.args[1] for call in save_status.call_args_list]
    assert statuses[0] == JobStatus.processing
    assert statuses[-1] == JobStatus.failed


def test_process_job_retries_before_failing(mocker):
    mocker.patch.object(worker, "MAX_ATTEMPTS", 3)
    sleep = mocker.patch.object(worker, "time").sleep
    mocker.patch.object(worker, "save_job_status")
    mocker.patch.object(worker, "_acknowledge")
    extract = mocker.patch.object(
        worker, "extract_pages_from_pdf", side_effect=ValueError("bad pdf")
    )
    data = {
        "job_id": "j1",
        "file_name": "broken.pdf",
        "document_id": "d1",
        "file_bytes": base64.b64encode(b"not a pdf").decode(),
    }

    worker.process_job("1-0", data)

    assert extract.call_count == 3
    # Two back-off sleeps between the three attempts.
    assert sleep.call_count == 2


def _run_failing_job(mocker, error):
    mocker.patch.object(worker, "MAX_ATTEMPTS", 3)
    mocker.patch.object(worker, "time")
    save_status = mocker.patch.object(worker, "save_job_status")
    acknowledge = mocker.patch.object(worker, "_acknowledge")
    extract = mocker.patch.object(worker, "extract_pages_from_pdf", side_effect=error)
    data = {
        "job_id": "j1",
        "file_name": "broken.pdf",
        "document_id": "d1",
        "file_bytes": base64.b64encode(b"not a pdf").decode(),
    }

    assert worker.process_job("1-0", data) is False
    acknowledge.assert_called_once_with("1-0")
    return extract, save_status


def test_unreadable_pdf_fails_once_with_its_reason(mocker):
    extract, save_status = _run_failing_job(
        mocker, UnreadablePdf("This file could not be read as a PDF.")
    )

    assert extract.call_count == 1
    assert save_status.call_args.args[1:3] == (
        JobStatus.failed, "This file could not be read as a PDF."
    )


def test_unexpected_errors_are_not_shown_to_users(mocker):
    _, save_status = _run_failing_job(
        mocker, RuntimeError("mongodb://user:secret@host")
    )

    assert save_status.call_args.args[2] == (
        "Processing failed. Please try uploading the document again."
    )


def test_open_failure_cause_is_logged_but_not_shown_to_users(mocker):
    error = UnreadablePdf("This file could not be read as a PDF.")
    error.__cause__ = RuntimeError("broken xref table")
    log = mocker.patch.object(worker, "logger")

    _, save_status = _run_failing_job(mocker, error)

    assert "broken xref table" in log.warning.call_args.args[0]
    assert save_status.call_args.args[2] == "This file could not be read as a PDF."


PDF_JOB = {
    "job_id": "j1",
    "file_name": "a.pdf",
    "document_id": "d1",
    "file_bytes": base64.b64encode(b"pdf").decode(),
}


@pytest.mark.parametrize("error,succeeds,attempts", [
    (None, True, 1),
    (UnreadablePdf("Scanned."), False, 1),
    (RuntimeError("boom"), False, 2),
], ids=["completed", "unreadable", "failed"])
def test_failed_status_writes_never_leave_a_job_unacknowledged(mocker, mock_redis, error, succeeds, attempts):
    mock_redis.setex.side_effect = ConnectionError("redis down")
    queue = mocker.patch.object(worker, "redis_client")
    mocker.patch.object(worker, "MAX_ATTEMPTS", 2)
    mocker.patch.object(worker, "time")
    log = mocker.patch.object(worker, "logger")
    extract = mocker.patch.object(
        worker, "extract_pages_from_pdf", side_effect=error, return_value=["Some text"]
    )
    mocker.patch.object(worker, "store_document_chunks", return_value=True)
    mocker.patch.object(worker, "save_document_metadata_sync", return_value=True)

    assert worker.process_job("1-0", PDF_JOB) is succeeds

    queue.xack.assert_called_once_with(worker.STREAM_KEY, worker.CONSUMER_GROUP, "1-0")
    queue.xdel.assert_called_once_with(worker.STREAM_KEY, "1-0")
    # A finished job is not processed again just because its status was not saved.
    assert extract.call_count == attempts
    warnings = [call.args[0] for call in log.warning.call_args_list]
    assert sum("Could not save status" in warning for warning in warnings) == 2


def test_a_job_that_crashes_is_logged(mocker):
    queue = mocker.patch.object(worker, "redis_client")
    queue.xpending_range.return_value = []
    stop = threading.Event()

    def read(**kwargs):
        stop.set()
        return [["stream", [("1-0", {"file_name": "no job id"})]]]

    queue.xreadgroup.side_effect = read
    log = mocker.patch.object(worker, "logger")

    worker.run_worker(stop)

    assert "KeyError" in log.error.call_args.args[0]
