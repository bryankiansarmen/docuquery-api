import asyncio, hashlib, os
from fastapi import APIRouter, UploadFile, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
from app.services.stream import publish_upload_job, get_job_status
from app.models.schemas import JobStatus
from app.dependencies import verify_api_key, get_tenant_id
from app.rate_limit import VISITOR_UPLOADS, rate_limit
from app.services.document import get_document_metadata

router = APIRouter()

# The web app sends uploads through Vercel, which refuses requests over 4.5 MB.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(4 * 1024 * 1024)))
# The request also carries the multipart boundaries and headers around the file.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


@router.post("/upload", dependencies=[Depends(verify_api_key), Depends(rate_limit(10, visitor=VISITOR_UPLOADS))], status_code=202)
async def upload_document(file: UploadFile, request: Request, tenant_id: str = Depends(get_tenant_id)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    content_length = request.headers.get("content-length")
    max_request_bytes = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
    if content_length and content_length.isdigit() and int(content_length) > max_request_bytes:
        raise HTTPException(status_code=413, detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")

    document_id = hashlib.sha256(file_bytes).hexdigest()

    # Mongo is the source of truth for /documents and its metadata is written last,
    # so it alone decides whether a document is already processed.
    if await get_document_metadata(document_id, tenant_id=tenant_id):
        return JSONResponse(
            content={
                "message": "Document already processed",
                "status": JobStatus.completed,
                "document_id": document_id,
            },
            status_code=200
        )

    job_id = await asyncio.to_thread(
        publish_upload_job, document_id, file.filename, file_bytes, tenant_id
    )

    return {
        "message": "Document accepted for processing",
        "job_id": job_id,
        "status": JobStatus.pending,
        "document_id": document_id,
    }


@router.get("/upload/status/{job_id}", dependencies=[Depends(verify_api_key), Depends(rate_limit(1200, visitor=[(240, 60)]))])
async def get_upload_status(job_id: str, tenant_id: str = Depends(get_tenant_id)):
    status = await asyncio.to_thread(get_job_status, job_id)
    if not status or status.get("tenant_id", "default") != tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return status