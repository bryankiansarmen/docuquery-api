import asyncio, traceback, uuid
from contextlib import aclosing
from fastapi import APIRouter, HTTPException, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from app.errors import STORAGE_UNAVAILABLE_DETAIL, StorageUnavailable
from app.models.schemas import Question
from app.services.answering import DocumentRef, answer_events
from app.services.cache import get_active_document
from app.services.document import get_document_metadata
from app.services.pinecone_vector import VectorSearchError
from app.dependencies import verify_api_key, get_tenant_id
from app.rate_limit import VISITOR_QUESTIONS, rate_limit
from loguru import logger

router = APIRouter()

# Both routes count together, or using both would double the allowance.
limit_questions = rate_limit(30, visitor=VISITOR_QUESTIONS, scope="questions")

SEARCH_UNAVAILABLE_DETAIL = "Document search is temporarily unavailable"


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


async def resolve_session_id(question: Question) -> str:
    return question.session_id or str(uuid.uuid4())


def log_failure(error: Exception, session_id: str) -> None:
    """Log where a question failed, without its text.

    The message of the error is left out, because providers can quote the prompt.
    """
    logger.error(
        "Error answering a question in session {!r}: {} (status {})\n{}",
        session_id,
        type(error).__name__,
        getattr(error, "status_code", None),
        "".join(traceback.format_tb(error.__traceback__)),
    )


@router.post("/ask", dependencies=[Depends(verify_api_key), Depends(limit_questions)])
async def ask_question(
    question: Question,
    document: DocumentRef = Depends(resolve_document),
    tenant_id: str = Depends(get_tenant_id),
    session_id: str = Depends(resolve_session_id),
):
    result = None
    try:
        async for event, data in answer_events(question.message, document, tenant_id, session_id):
            if event == "done":
                result = data
    except VectorSearchError:
        raise HTTPException(status_code=503, detail=SEARCH_UNAVAILABLE_DETAIL)
    except StorageUnavailable:
        raise
    except Exception as error:
        # Log the failure but never leak internals to the client.
        log_failure(error, session_id)
        raise HTTPException(status_code=500, detail="Internal server error")
    return result


async def open_answer_events(
    question: Question,
    document: DocumentRef = Depends(resolve_document),
    tenant_id: str = Depends(get_tenant_id),
    session_id: str = Depends(resolve_session_id),
):
    """Run the pipeline for one stream and close it when the request ends.

    This is a dependency because FastAPI does not close an endpoint generator when
    the client leaves, but it does always tear down dependencies.
    """
    async with aclosing(answer_events(question.message, document, tenant_id, session_id)) as events:
        yield events


@router.post(
    "/ask/stream",
    response_class=EventSourceResponse,
    dependencies=[Depends(verify_api_key), Depends(limit_questions)],
)
async def ask_question_stream(
    question: Question,
    events=Depends(open_answer_events),
    # Resolved once per request, so this is the id the pipeline uses.
    session_id: str = Depends(resolve_session_id),
):
    """Answer like ``/ask``, as server-sent ``delta`` events then ``done`` or ``error``."""
    try:
        async for event, data in events:
            yield ServerSentEvent(event=event, data=data)
        return
    except VectorSearchError:
        detail = SEARCH_UNAVAILABLE_DETAIL
    except StorageUnavailable:
        detail = STORAGE_UNAVAILABLE_DETAIL
    except Exception as error:
        # The response has started, so failures can only be reported as events.
        log_failure(error, session_id)
        detail = "The answer could not be completed. Please try again."
    yield ServerSentEvent(event="error", data={"detail": detail})
