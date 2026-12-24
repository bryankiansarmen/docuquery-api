import asyncio
import os
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import AsyncIterator

from loguru import logger

from app.clients.openrouter import get_chat_client
from app.services.cache import create_answer_key, get_answer_cache, save_answer_cache
from app.services.chat import get_chat_history, save_chat_turn
from app.services.llm import AnswerCutShort, stream_answer
from app.services.pinecone_vector import (
    embed_question,
    get_semantic_question_cache,
    save_semantic_question_cache,
    search_document_chunks,
)

NO_CONTEXT_ANSWER = "I couldn't find anything in this document that answers that question."
CUT_SHORT_NOTE = "\n\n_This answer was cut short because it reached the length limit._"
SEARCH_RESULTS = 8
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "40000"))
MAX_EXCERPT_CHARS = 240

# The event loop only keeps weak references to tasks, so hold them until done.
_background_tasks: set[asyncio.Task] = set()


@dataclass(frozen=True)
class DocumentRef:
    document_id: str
    file_name: str


def limit_context(chunks: list[dict]) -> list[dict]:
    """Keep the best-ranked passages within MAX_CONTEXT_CHARS, cutting the last one."""
    kept = []
    remaining = MAX_CONTEXT_CHARS
    for chunk in chunks:
        if remaining <= 0:
            break
        kept.append({**chunk, "text": chunk["text"][:remaining]})
        remaining -= len(chunk["text"])
    return kept


def to_sources(chunks: list[dict]) -> list[dict]:
    """Describe the chunks for the reader, keeping the best-ranked one per page."""
    sources = []
    seen_pages = set()
    for chunk in chunks:
        page = chunk["page"]
        if page is not None and page in seen_pages:
            continue
        seen_pages.add(page)
        sources.append({"page": page, "excerpt": " ".join(chunk["text"].split())[:MAX_EXCERPT_CHARS]})
    return sources


async def answer_events(
    question: str, document: DocumentRef, tenant_id: str, session_id: str
) -> AsyncIterator[tuple[str, dict]]:
    """Answer a question as ("delta", {"text"}) events followed by one ("done", {...}).

    Search, storage and model errors propagate; nothing is saved when they do.
    """
    document_id = document.document_id

    async def finish(answer: str, sources: list[dict], cache_type: str | None) -> dict:
        try:
            await save_chat_turn(document_id, tenant_id, session_id, question, answer, sources=sources)
        except Exception as error:
            logger.error("Could not save chat turn ({})", type(error).__name__)
        return {
            "answer": answer,
            "session_id": session_id,
            "source_file": document.file_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cache_type": cache_type,
            "sources": sources,
        }

    history = await get_chat_history(document_id, tenant_id, session_id)
    # A follow-up depends on its conversation, so only first questions use the caches.
    use_caches = not history
    cache_key = create_answer_key(question, document_id, tenant_id)

    if use_caches:
        cached = await asyncio.to_thread(get_answer_cache, cache_key)
        if cached:
            logger.info("Exact cache hit")
            yield "delta", {"text": cached["answer"]}
            yield "done", await finish(cached["answer"], cached["sources"], "exact")
            return

    search_text = f"{history[-1]['question']}\n{question}" if history else question
    dense = await asyncio.to_thread(embed_question, search_text)

    if use_caches:
        cached = await asyncio.to_thread(
            get_semantic_question_cache, question, document_id, tenant_id, dense=dense
        )
        if cached:
            logger.info("Semantic question cache hit")
            yield "delta", {"text": cached["answer"]}
            yield "done", await finish(cached["answer"], cached["sources"], "semantic_question")
            return

    chunks = await asyncio.to_thread(
        search_document_chunks,
        search_text,
        tenant_id=tenant_id,
        n=SEARCH_RESULTS,
        document_id=document_id,
        dense=dense,
    )
    chunks = limit_context(chunks)
    if not chunks:
        # Do not ask the model with no evidence, and do not cache the result.
        logger.warning("No chunks retrieved for question")
        yield "delta", {"text": NO_CONTEXT_ANSWER}
        yield "done", await finish(NO_CONTEXT_ANSWER, [], "no_context")
        return

    pieces = []
    is_complete = True
    try:
        # Without aclosing, a consumer that stops early would leave the model stream open.
        async with aclosing(stream_answer(question, chunks, history, get_chat_client())) as stream:
            async for piece in stream:
                pieces.append(piece)
                yield "delta", {"text": piece}
    except AnswerCutShort:
        is_complete = False

    answer = "".join(pieces)
    if not answer.strip():
        raise RuntimeError("The model returned an empty answer")
    if not is_complete:
        answer += CUT_SHORT_NOTE
        yield "delta", {"text": CUT_SHORT_NOTE}

    sources = to_sources(chunks)
    result = await finish(answer, sources, None)
    if use_caches and is_complete:
        # Before the last yield: a consumer may stop at "done" and never resume us.
        task = asyncio.create_task(
            _save_caches(cache_key, question, answer, sources, document, tenant_id, dense)
        )
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
    yield "done", result


async def _save_caches(
    cache_key: str,
    question: str,
    answer: str,
    sources: list[dict],
    document: DocumentRef,
    tenant_id: str,
    dense: list[float],
) -> None:
    try:
        await asyncio.to_thread(save_answer_cache, cache_key, {"answer": answer, "sources": sources})
    except Exception as error:
        logger.error("Exact cache write failed ({})", type(error).__name__)
    try:
        await asyncio.to_thread(
            save_semantic_question_cache,
            question,
            answer,
            document.file_name,
            document.document_id,
            tenant_id,
            sources=sources,
            dense=dense,
        )
    except Exception as error:
        logger.error("Semantic cache write failed ({})", type(error).__name__)
