import pytest
from unittest.mock import AsyncMock
from app.routes import upload
from app.services import store as store_mod
import hashlib

@pytest.fixture(autouse=True)
def clean_document_store():
    # Reset internal memory state before each test
    store_mod.DOCUMENT_STORE.clear()

def test_upload_non_pdf(client):
    response = client.post(
        "/upload",
        files={"file": ("test.txt", b"hello text")},
        headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 400
    assert "Only PDF files are supported" in response.json()["detail"]

def test_upload_pdf_already_active_in_memory(client, mocker):
    file_bytes = b"hello pdf"
    document_id = hashlib.sha256(file_bytes).hexdigest()

    store_mod.DOCUMENT_STORE.setdefault("default", {}).update({
        "document_id": document_id,
        "page_count": 5,
        "chunk_count": 10
    })
    mocker.patch(
        "app.routes.upload.get_document_metadata",
        new_callable=AsyncMock,
        return_value={"document_id": document_id, "file_name": "test.pdf"},
    )

    response = client.post(
        "/upload",
        files={"file": ("test.pdf", file_bytes)},
        headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "Document already active"
    assert data["status"] == "completed"
    assert data["document_id"] == document_id

def test_upload_pdf_already_in_redis(client, mocker):
    file_bytes = b"hello pdf"
    document_id = hashlib.sha256(file_bytes).hexdigest()

    # Mock cache hit for existing metadata
    mocker.patch("app.routes.upload.get_redis_metadata", return_value={
        "document_id": document_id,
        "file_name": "test.pdf",
        "page_count": 3,
        "chunk_count": 6
    })
    mocker.patch(
        "app.routes.upload.get_document_metadata",
        new_callable=AsyncMock,
        return_value={"document_id": document_id, "file_name": "test.pdf"},
    )

    response = client.post(
        "/upload",
        files={"file": ("test.pdf", file_bytes)},
        headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "Document already processed"
    assert data["status"] == "completed"

    # Verify the tenant-scoped memory store was updated from cache
    assert store_mod.DOCUMENT_STORE["default"]["document_id"] == document_id

def test_upload_pdf_success_async_start(client, mocker):
    mocker.patch("app.routes.upload.get_redis_metadata", return_value=None)
    mock_publish = mocker.patch("app.routes.upload.publish_upload_job", return_value="test-job-id")

    file_bytes = b"brand new pdf"

    response = client.post(
        "/upload",
        files={"file": ("test.pdf", file_bytes)},
        headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 202
    data = response.json()
    assert data["message"] == "Document accepted for processing"
    assert data["job_id"] == "test-job-id"
    assert data["status"] == "pending"
    assert data["document_id"] == hashlib.sha256(file_bytes).hexdigest()

    mock_publish.assert_called_once()

def test_upload_reprocesses_when_redis_metadata_is_stale(client, mocker):
    """A Redis hit without Mongo metadata must not strand the document."""
    file_bytes = b"hello pdf"
    document_id = hashlib.sha256(file_bytes).hexdigest()
    mocker.patch("app.routes.upload.get_redis_metadata", return_value={
        "document_id": document_id,
        "file_name": "test.pdf",
    })
    mocker.patch(
        "app.routes.upload.get_document_metadata",
        new_callable=AsyncMock,
        return_value=None,
    )
    mock_publish = mocker.patch("app.routes.upload.publish_upload_job", return_value="new-job")

    response = client.post(
        "/upload",
        files={"file": ("test.pdf", file_bytes)},
        headers={"X-API-Key": "test-api-key"},
    )

    assert response.status_code == 202
    assert response.json()["job_id"] == "new-job"
    mock_publish.assert_called_once()


def test_get_upload_status_success(client, mocker):
    mocker.patch("app.routes.upload.get_job_status", return_value={
        "job_id": "test-job",
        "status": "processing",
        "message": "Working on it"
    })

    response = client.get(
        "/upload/status/test-job",
        headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "processing"

def test_get_upload_status_not_found(client, mocker):
    mocker.patch("app.routes.upload.get_job_status", return_value=None)

    response = client.get(
        "/upload/status/missing-job",
        headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 404
    assert "Job not found" in response.json()["detail"]

def test_get_upload_status_hides_other_tenant(client, mocker):
    mocker.patch("app.routes.upload.get_job_status", return_value={
        "job_id": "test-job",
        "status": "completed",
        "message": "Done",
        "tenant_id": "tenant-a",
    })

    response = client.get(
        "/upload/status/test-job",
        headers={"X-API-Key": "test-api-key", "X-Tenant-Id": "tenant-b"},
    )

    assert response.status_code == 404


def test_upload_without_redis_returns_503(client, mocker):
    mocker.patch("app.services.stream.redis_client", None)
    response = client.post("/upload", files={"file": ("a.pdf", b"%PDF")},
                           headers={"X-API-Key": "test-api-key"})
    assert response.status_code == 503


def test_upload_when_redis_call_fails_returns_503(client, mock_redis):
    mock_redis.xadd.side_effect = Exception("redis down")
    response = client.post("/upload", files={"file": ("a.pdf", b"%PDF")},
                           headers={"X-API-Key": "test-api-key"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Document storage is temporarily unavailable"}


OUTAGE = {"detail": "Document storage is temporarily unavailable"}


def test_upload_status_without_redis_returns_503(client, mocker):
    mocker.patch("app.services.stream.redis_client", None)
    response = client.get("/upload/status/job-1", headers={"X-API-Key": "test-api-key"})
    assert (response.status_code, response.json()) == (503, OUTAGE)


def test_upload_status_when_redis_call_fails_returns_503(client, mock_redis):
    mock_redis.get.side_effect = Exception("redis down")
    response = client.get("/upload/status/job-1", headers={"X-API-Key": "test-api-key"})
    assert (response.status_code, response.json()) == (503, OUTAGE)


def test_upload_status_for_absent_job_stays_404(client, mock_redis):
    mock_redis.get.return_value = None
    response = client.get("/upload/status/job-1", headers={"X-API-Key": "test-api-key"})
    assert response.status_code == 404
