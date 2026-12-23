import asyncio, uuid
from fastapi import APIRouter, HTTPException, Depends
from app.errors import StorageUnavailable
from app.models.schemas import Question
from app.services.answering import DocumentRef, answer_events
from app.services.cache import get_active_document
from app.services.document import get_document_metadata
from app.services.pinecone_vector import VectorSearchError
from app.dependencies import verify_api_key, get_tenant_id
from app.rate_limit import rate_limit
from loguru import logger

router = APIRouter()


async def resolve_document(question: Question, tenant_id: str = Depends(get_tenant_id)) -> DocumentRef:
    """Find the document a question is about.

    The parameter must share its name with the endpoint's ``question``: FastAPI
    then reads both from one request body instead of nesting them.
    """
    document_id = question.document_id
    if document_id:
        # An explicit document_id that cannot be found is an error (never
        # silently fall back to a different, "active" document).
        document = await get_document_metadata(document_id, tenant_id=tenant_id)
        if not document:
            raise HTTPException(status_code=400, detail="Document not found. Please upload the document first.")
    else:
        # No document id supplied: use the most recently processed document.
        document = await asyncio.to_thread(get_active_document, tenant_id) or {}
        document_id = document.get("document_id")

    file_name = document.get("file_name")
    if not document_id or not file_name:
        raise HTTPException(status_code=400, detail="No document uploaded yet. Please upload a PDF first.")
    return DocumentRef(document_id=document_id, file_name=file_name)


@router.post("/ask", dependencies=[Depends(verify_api_key), Depends(rate_limit(30, 60))])
async def ask_question(
    question: Question,
    document: DocumentRef = Depends(resolve_document),
    tenant_id: str = Depends(get_tenant_id),
):
    session_id = question.session_id or str(uuid.uuid4())
    result = None
    try:
        async for event, data in answer_events(question.message, document, tenant_id, session_id):
            if event == "done":
                result = data
    except VectorSearchError:
        raise HTTPException(status_code=503, detail="Document search is temporarily unavailable")
    except StorageUnavailable:
        raise
    except Exception:
        # Log the full traceback but never leak internals to the client.
        logger.exception(f"Error processing question: {question.message}")
        raise HTTPException(status_code=500, detail="Internal server error")
    return result
