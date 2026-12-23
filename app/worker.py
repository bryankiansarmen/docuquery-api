import base64, os, threading, time
from concurrent.futures import Future, ThreadPoolExecutor
from loguru import logger
from app.db.redis import redis_client
from app.services.stream import (
    STREAM_KEY,
    CONSUMER_GROUP,
    CONSUMER_NAME,
    save_job_status,
    create_consumer_group,
)
from app.services.pdf import extract_pages_from_pdf, chunk_pages, UnreadablePdf
from app.services.pinecone_vector import store_document_chunks
from app.services.document import save_document_metadata_sync
from app.services.cache import save_document_metadata as save_redis_metadata
from app.models.schemas import DocumentMetadata, JobStatus

MAX_ATTEMPTS = int(os.getenv("WORKER_MAX_ATTEMPTS", "3"))
WORKER_CONCURRENCY = int(os.getenv("WORKER_CONCURRENCY", "2"))
# A job may legitimately run for minutes. Reclaim only messages that have been
# idle long enough to be abandoned, and retry the scan periodically.
PENDING_RECLAIM_MIN_IDLE_MS = int(os.getenv("PENDING_RECLAIM_MIN_IDLE_MS", "900000"))
RECLAIM_INTERVAL_SECONDS = int(os.getenv("WORKER_RECLAIM_INTERVAL_SECONDS", "60"))


def _acknowledge(message_id: str) -> None:
    """Remove a finished entry from the pending list *and* from the stream."""
    try:
        redis_client.xack(STREAM_KEY, CONSUMER_GROUP, message_id)
        redis_client.xdel(STREAM_KEY, message_id)
    except Exception as error:
        logger.warning(f"Could not acknowledge job {message_id}: {error}")


def _save_status(job_id: str, status: JobStatus, message: str, tenant_id: str) -> None:
    """Best effort: a job must still finish and be acknowledged when this write fails."""
    try:
        save_job_status(job_id, status, message, tenant_id)
    except Exception as error:
        logger.warning(f"Could not save status {status.value} of job {job_id}: {error}")


def _log_crash(future: Future) -> None:
    # Nothing else reads a job's future, so its exception would vanish.
    error = future.exception()
    if error:
        logger.error(f"Job crashed and was not acknowledged: {error!r}")


def process_job(message_id: str, data: dict) -> bool:
    job_id = data["job_id"]
    file_name = data["file_name"]
    document_id = data["document_id"]
    tenant_id = data.get("tenant_id", "default")

    logger.info(f"Processing job {job_id} for {file_name}")
    _save_status(job_id, JobStatus.processing, "", tenant_id)

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            file_bytes = base64.b64decode(data["file_bytes"])
            pages = extract_pages_from_pdf(file_bytes)
            chunks = chunk_pages(pages)
            if not chunks:
                raise ValueError("No text chunks could be extracted from PDF")

            if not store_document_chunks(chunks, file_name, document_id, tenant_id):
                raise RuntimeError("Failed to store document chunks")

            metadata = DocumentMetadata(
                document_id=document_id,
                file_name=file_name,
                page_count=len(pages),
                chunk_count=len(chunks),
                user_id=tenant_id,
            )
            if not save_document_metadata_sync(metadata):
                raise RuntimeError("Failed to save document metadata")

            # Persist to Redis too so de-dup + active-document recovery survive restarts.
            save_redis_metadata(document_id, metadata.model_dump(), tenant_id)

            _save_status(
                job_id, JobStatus.completed, f"Processed {len(chunks)} chunks", tenant_id
            )
            logger.info(f"Job {job_id} completed")
            _acknowledge(message_id)
            return True
        except UnreadablePdf as e:
            # Retrying cannot fix the file, and its message is safe to show.
            _save_status(job_id, JobStatus.failed, str(e), tenant_id)
            _acknowledge(message_id)
            cause = f" (cause: {e.__cause__})" if e.__cause__ else ""
            logger.warning(f"Job {job_id} failed, unreadable PDF: {e}{cause}")
            return False
        except Exception as e:
            last_error = e
            logger.error(f"Job {job_id} attempt {attempt}/{MAX_ATTEMPTS} failed: {e}")
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** attempt)

    # The exception text can hold hosts or credentials, so it only goes to the log.
    _save_status(
        job_id,
        JobStatus.failed,
        "Processing failed. Please try uploading the document again.",
        tenant_id,
    )
    _acknowledge(message_id)
    logger.error(f"Job {job_id} permanently failed: {last_error}")
    return False


def reclaim_pending() -> list[tuple[str, dict]]:
    """Claim messages left pending by a previous (crashed) worker.

    Returns the claimed entries so the caller can submit them to its executor.
    The scan pages through the pending list instead of stopping at the first
    100 entries.
    """
    if not redis_client:
        return []
    try:
        pending_ids = []
        start = "-"
        while True:
            page = redis_client.xpending_range(
                STREAM_KEY, CONSUMER_GROUP, min=start, max="+", count=100
            )
            if not page:
                break
            # redis-py exposes the pending entry id as ``message_id``. Skip
            # entries this same consumer is still working on: they are live
            # jobs, not abandoned ones left by a crashed process.
            pending_ids.extend(
                entry["message_id"]
                for entry in page
                if entry.get("consumer") != CONSUMER_NAME
            )
            if len(page) < 100:
                break
            # Page from the last row of the raw page, not the filtered list,
            # which can be empty when every row belongs to this consumer.
            start = f"({page[-1]['message_id']}"

        if not pending_ids:
            return []
        claimed = redis_client.xclaim(
            STREAM_KEY, CONSUMER_GROUP, CONSUMER_NAME,
            PENDING_RECLAIM_MIN_IDLE_MS, pending_ids,
        )
        logger.info(f"Reclaimed {len(claimed)} idle pending jobs")
        return [(entry[0], entry[1]) for entry in claimed]
    except Exception as e:
        logger.warning(f"Could not reclaim pending jobs: {e}")
        return []


def run_worker(stop_event: threading.Event = None):
    if redis_client is None:
        logger.error("Worker not started: Redis client is not initialized")
        return

    logger.info("Worker started, waiting for jobs...")
    create_consumer_group()

    with ThreadPoolExecutor(max_workers=WORKER_CONCURRENCY) as executor:
        futures = []

        def submit(message_id, data):
            future = executor.submit(process_job, message_id, data)
            future.add_done_callback(_log_crash)
            futures.append(future)

        last_reclaim = 0.0
        while not (stop_event and stop_event.is_set()):
            try:
                futures = [f for f in futures if not f.done()]

                now = time.monotonic()
                if now - last_reclaim >= RECLAIM_INTERVAL_SECONDS:
                    for message_id, data in reclaim_pending():
                        submit(message_id, data)
                    last_reclaim = now

                free_slots = WORKER_CONCURRENCY - len(futures)
                if free_slots <= 0:
                    # Do not read more payloads than the executor can hold.
                    time.sleep(0.1)
                    continue

                messages = redis_client.xreadgroup(
                    groupname=CONSUMER_GROUP,
                    consumername=CONSUMER_NAME,
                    streams={STREAM_KEY: ">"},
                    count=free_slots,
                    block=5000,
                )

                if not messages:
                    # Avoid a tight spin while idle.
                    time.sleep(0.2 if not futures else 0.1)
                    continue

                for _stream, entries in messages:
                    for message_id, data in entries:
                        submit(message_id, data)
            except Exception as e:
                logger.error(f"Worker error: {e}")
                time.sleep(2)


def start_worker_thread() -> threading.Thread:
    """Run the upload worker on a daemon thread.

    Used on single-service (free-tier) deployments where there is no separate
    Render background worker. Only enable this when no dedicated worker runs.
    """
    def _run():
        try:
            run_worker()
        except Exception:
            logger.exception("In-process upload worker stopped unexpectedly")

    thread = threading.Thread(target=_run, name="upload-worker", daemon=True)
    thread.start()
    logger.info("In-process upload worker started (WORKER_IN_PROCESS=true)")
    return thread


if __name__ == "__main__":
    run_worker()