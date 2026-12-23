import base64, json, os, uuid
from app.db.redis import redis_client
from app.errors import StorageUnavailable
from loguru import logger

STREAM_KEY = "docquery:upload_jobs"
CONSUMER_GROUP = "upload_worker"
# Unique consumer name per process so multiple workers can share the group.
CONSUMER_NAME = f"worker_{os.getpid()}_{uuid.uuid4().hex[:6]}"

def publish_upload_job(
    document_id: str,
    file_name: str,
    file_bytes: bytes,
    tenant_id: str | None = None,
) -> str:
    """Publish a PDF processing job with the file bytes embedded in the stream.

    The bytes are base64-encoded so the job is portable across hosts (e.g. a
    separate worker container with no shared filesystem). A 'pending' status is
    written immediately so status polling never 404s right after upload.
    """
    if not redis_client:
        logger.warning("Redis unavailable, cannot publish upload job")
        raise StorageUnavailable("Redis client not initialized")

    job_id = str(uuid.uuid4())
    try:
        # Written before queueing so it can never overwrite the worker's status.
        save_job_status(job_id, "pending", "Queued for processing", tenant_id)
        redis_client.xadd(STREAM_KEY, {
            "job_id": job_id,
            "document_id": document_id,
            "file_name": file_name,
            "file_bytes": base64.b64encode(file_bytes).decode("ascii"),
            "tenant_id": tenant_id or "default",
        })
    except Exception as e:
        logger.error(f"Failed to publish upload job: {e}")
        raise StorageUnavailable("Failed to publish upload job") from e

    logger.info(f"Published upload job: {job_id} for {file_name}")

    return job_id

def create_consumer_group():
    if not redis_client:
        logger.warning("Redis client not initialized, skipping consumer group creation")
        return

    try:
        redis_client.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0", mkstream=True)
        logger.info(f"Created consumer group: {CONSUMER_GROUP}")
    except Exception as e:
        if "BUSYGROUP" in str(e):
            logger.info(f"Consumer group {CONSUMER_GROUP} already exists")
        else:
            logger.error(f"Failed to create consumer group: {e}")
            raise

def get_job_status(job_id: str) -> dict | None:
    if not redis_client:
        logger.warning("Redis unavailable, cannot read job status")
        raise StorageUnavailable("Redis client not initialized")

    try:
        value = redis_client.get(f"job:{job_id}")
    except Exception as e:
        logger.error(f"Failed to read job status: {e}")
        raise StorageUnavailable("Failed to read job status") from e

    return json.loads(value) if value else None

def save_job_status(
    job_id: str,
    status: str,
    message: str = "",
    tenant_id: str | None = None,
):
    if not redis_client:
        return

    payload = {
        "job_id": job_id,
        "status": status,
        "message": message,
    }
    if tenant_id:
        payload["tenant_id"] = tenant_id
    redis_client.setex(f"job:{job_id}", 86400, json.dumps(payload))  # 24hr TTL
