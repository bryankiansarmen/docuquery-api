import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.errors import StorageUnavailable
from app.services import answering
from app.services.answering import DocumentRef, answer_events, to_sources
from app.services.cache import create_answer_key
from app.services.llm import AnswerCutShort
from app.services.pinecone_vector import VectorSearchError

DOCUMENT = DocumentRef(document_id="doc-1", file_name="report.pdf")
CHUNKS = [{"text": "alpha", "page": 3}]
SOURCES = [{"page": 3, "excerpt": "alpha"}]
CUT_SHORT_NOTE = "\n\n_This answer was cut short because it reached the length limit._"
DENSE = [0.1, 0.2]


def start(question="Who is the CEO?"):
    return answer_events(question, DOCUMENT, "tenant-1", "session-1")


async def finish_background_tasks():
    await asyncio.gather(*answering._background_tasks)


async def collect(question="Who is the CEO?"):
    events = [event async for event in start(question)]
    await finish_background_tasks()
    return events


def model_yields(mocks, *items):
    """Make the model stream these pieces; an exception among them is raised."""
    async def stream(question, chunks, history, client):
        try:
            for item in items:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            mocks.stream_closed = True

    mocks.stream_closed = False
    mocks.stream_answer.side_effect = stream


@pytest.fixture
def mocks(mocker):
    def patch(name, **kwargs):
        return mocker.patch(f"app.services.answering.{name}", **kwargs)

    mocks = SimpleNamespace(
        get_chat_history=patch("get_chat_history", new_callable=AsyncMock, return_value=[]),
        save_chat_turn=patch("save_chat_turn", new_callable=AsyncMock),
        get_answer_cache=patch("get_answer_cache", return_value=None),
        save_answer_cache=patch("save_answer_cache"),
        get_semantic=patch("get_semantic_question_cache", return_value=None),
        save_semantic=patch("save_semantic_question_cache"),
        embed_question=patch("embed_question", return_value=DENSE),
        search=patch("search_document_chunks", return_value=CHUNKS),
        get_chat_client=patch("get_chat_client", return_value="chat-client"),
        stream_answer=patch("stream_answer", new_callable=MagicMock),
    )
    model_yields(mocks, "Hel", "lo")
    return mocks


def assert_nothing_kept(mocks):
    mocks.save_chat_turn.assert_not_awaited()
    assert_nothing_cached(mocks)


def assert_nothing_cached(mocks):
    assert not answering._background_tasks
    mocks.save_answer_cache.assert_not_called()
    mocks.save_semantic.assert_not_called()


async def test_first_question_streams_then_finishes(mocks):
    events = await collect()

    assert [e[0] for e in events] == ["delta", "delta", "done"]
    assert [e[1] for e in events[:2]] == [{"text": "Hel"}, {"text": "lo"}]
    done = events[-1][1]
    assert datetime.fromisoformat(done.pop("timestamp")).tzinfo is not None
    assert done == {
        "answer": "Hello",
        "session_id": "session-1",
        "source_file": "report.pdf",
        "cache_type": None,
        "sources": SOURCES,
    }
    mocks.embed_question.assert_called_once_with("Who is the CEO?")
    mocks.get_semantic.assert_called_once_with("Who is the CEO?", "doc-1", "tenant-1", dense=DENSE)
    mocks.search.assert_called_once_with(
        "Who is the CEO?", tenant_id="tenant-1", n=8, document_id="doc-1", dense=DENSE
    )
    mocks.stream_answer.assert_called_once_with("Who is the CEO?", CHUNKS, [], "chat-client")
    mocks.save_chat_turn.assert_awaited_once_with(
        "doc-1", "tenant-1", "session-1", "Who is the CEO?", "Hello", sources=SOURCES
    )
    mocks.save_answer_cache.assert_called_once_with(
        create_answer_key("Who is the CEO?", "doc-1", "tenant-1"),
        {"answer": "Hello", "sources": SOURCES},
    )
    mocks.save_semantic.assert_called_once_with(
        "Who is the CEO?", "Hello", "report.pdf", "doc-1", "tenant-1", sources=SOURCES, dense=DENSE
    )


async def test_follow_up_skips_caches_and_searches_with_context(mocks):
    # Oldest first, as get_chat_history returns them.
    history = [
        {"question": "Where is the office?", "answer": "Cebu"},
        {"question": "Who is the CEO?", "answer": "Ana"},
    ]
    mocks.get_chat_history.return_value = history

    events = await collect("How old are they?")

    assert events[-1][1]["answer"] == "Hello"
    mocks.get_answer_cache.assert_not_called()
    mocks.get_semantic.assert_not_called()
    assert_nothing_cached(mocks)
    mocks.embed_question.assert_called_once_with("Who is the CEO?\nHow old are they?")
    assert mocks.search.call_args.args == ("Who is the CEO?\nHow old are they?",)
    # The model gets the question as asked; the history is passed separately.
    mocks.stream_answer.assert_called_once_with("How old are they?", CHUNKS, history, "chat-client")
    assert mocks.save_chat_turn.await_args.args[3] == "How old are they?"


async def test_exact_cache_hit_needs_no_embedding(mocks):
    mocks.get_answer_cache.return_value = {"answer": "Ana", "sources": SOURCES}

    events = await collect()

    assert events[0] == ("delta", {"text": "Ana"})
    assert [e[0] for e in events] == ["delta", "done"]
    done = events[-1][1]
    assert (done["answer"], done["cache_type"], done["sources"]) == ("Ana", "exact", SOURCES)
    mocks.embed_question.assert_not_called()
    mocks.stream_answer.assert_not_called()
    mocks.save_chat_turn.assert_awaited_once_with(
        "doc-1", "tenant-1", "session-1", "Who is the CEO?", "Ana", sources=SOURCES
    )
    assert_nothing_cached(mocks)


async def test_semantic_cache_hit(mocks):
    mocks.get_semantic.return_value = {"answer": "Ana", "sources": SOURCES}

    events = await collect()

    assert events[0] == ("delta", {"text": "Ana"})
    assert [e[0] for e in events] == ["delta", "done"]
    done = events[-1][1]
    assert (done["answer"], done["cache_type"], done["sources"]) == ("Ana", "semantic_question", SOURCES)
    assert done["source_file"] == "report.pdf"
    mocks.search.assert_not_called()
    mocks.stream_answer.assert_not_called()
    mocks.save_chat_turn.assert_awaited_once_with(
        "doc-1", "tenant-1", "session-1", "Who is the CEO?", "Ana", sources=SOURCES
    )
    assert_nothing_cached(mocks)


async def test_no_chunks_does_not_call_the_model(mocks):
    mocks.search.return_value = []

    events = await collect()

    assert [e[0] for e in events] == ["delta", "done"]
    done = events[-1][1]
    assert events[0][1]["text"] == done["answer"]
    assert "couldn't find anything" in done["answer"]
    assert (done["cache_type"], done["sources"]) == ("no_context", [])
    mocks.stream_answer.assert_not_called()
    mocks.save_chat_turn.assert_awaited_once()
    assert_nothing_cached(mocks)


async def test_model_failure_mid_answer_saves_nothing(mocks):
    model_yields(mocks, "Hel", RuntimeError("model failed"))

    with pytest.raises(RuntimeError, match="model failed"):
        await collect()

    assert_nothing_kept(mocks)


async def test_cut_off_answer_is_saved_with_a_note_but_not_cached(mocks):
    model_yields(mocks, "Hel", "lo", AnswerCutShort())

    events = await collect()

    assert [name for name, _ in events] == ["delta", "delta", "delta", "done"]
    assert events[2][1] == {"text": CUT_SHORT_NOTE}
    assert events[-1][1]["answer"] == "Hello" + CUT_SHORT_NOTE
    assert events[-1][1]["sources"] == SOURCES
    assert mocks.save_chat_turn.await_args.args[4] == "Hello" + CUT_SHORT_NOTE
    assert_nothing_cached(mocks)


async def test_leaving_at_the_cut_off_note_saves_nothing(mocks):
    model_yields(mocks, "Hel", AnswerCutShort())
    events = start()
    async for _, data in events:
        if data["text"] == CUT_SHORT_NOTE:
            break
    await events.aclose()

    assert_nothing_kept(mocks)


@pytest.mark.parametrize("pieces", [["  "], [], [AnswerCutShort()]])
async def test_blank_model_answer_is_an_error(mocks, pieces):
    model_yields(mocks, *pieces)

    with pytest.raises(RuntimeError):
        await collect()

    assert_nothing_kept(mocks)


async def test_closing_mid_answer_closes_the_model_stream_and_saves_nothing(mocks):
    events = start()
    assert await anext(events) == ("delta", {"text": "Hel"})
    assert not mocks.stream_closed

    await events.aclose()

    assert mocks.stream_closed
    assert_nothing_kept(mocks)


async def test_caches_are_written_when_the_consumer_stops_at_done(mocks):
    events = start()
    async for name, _ in events:
        if name == "done":
            break
    await events.aclose()
    await finish_background_tasks()

    mocks.save_answer_cache.assert_called_once()
    mocks.save_semantic.assert_called_once()


async def test_failed_cache_write_is_logged_and_does_not_stop_the_other(mocks, mocker):
    log = mocker.patch("app.services.answering.logger")
    mocks.save_answer_cache.side_effect = Exception("redis down")
    mocks.save_semantic.side_effect = Exception("pinecone down")

    # finish_background_tasks would raise anything a task let escape.
    events = await collect()

    assert events[-1][0] == "done"
    mocks.save_semantic.assert_called_once()
    assert log.error.call_count == 2
    assert not answering._background_tasks


async def test_history_write_failure_keeps_the_answer(mocks, mocker):
    log = mocker.patch("app.services.answering.logger")
    mocks.save_chat_turn.side_effect = Exception("mongo down")

    events = await collect()

    assert events[-1][0] == "done"
    assert events[-1][1]["answer"] == "Hello"
    log.error.assert_called_once()


async def test_history_outage_is_not_an_empty_history(mocks):
    mocks.get_chat_history.side_effect = StorageUnavailable("down")

    with pytest.raises(StorageUnavailable):
        await collect()

    mocks.get_answer_cache.assert_not_called()
    mocks.embed_question.assert_not_called()
    assert_nothing_kept(mocks)


@pytest.mark.parametrize("step", ["embed_question", "search"])
async def test_search_failure_propagates(mocks, step):
    getattr(mocks, step).side_effect = VectorSearchError("down")

    with pytest.raises(VectorSearchError):
        await collect()

    assert_nothing_kept(mocks)


@pytest.mark.parametrize("limit,texts", [
    (100, ["aaaa", "bbbb", "cc"]),
    (10, ["aaaa", "bbbb", "cc"]),
    (9, ["aaaa", "bbbb", "c"]),
    (6, ["aaaa", "bb"]),  # "cc" would fit in the rest of a smaller cut, but comes later
    (4, ["aaaa"]),
    (3, ["aaa"]),
])
async def test_context_is_limited_in_rank_order(mocks, mocker, limit, texts):
    mocker.patch("app.services.answering.MAX_CONTEXT_CHARS", limit)
    mocks.search.return_value = [
        {"text": "aaaa", "page": 5}, {"text": "bbbb", "page": 2}, {"text": "cc", "page": 9},
    ]

    events = await collect()

    sent = mocks.stream_answer.call_args.args[1]
    assert [chunk["text"] for chunk in sent] == texts
    # Only passages the model received are sources.
    assert [source["excerpt"] for source in events[-1][1]["sources"]] == texts
    assert [source["page"] for source in events[-1][1]["sources"]] == [5, 2, 9][:len(texts)]


def test_to_sources_keeps_the_best_chunk_of_each_page():
    chunks = [
        {"text": "best  of\n\tpage two", "page": 2},
        {"text": "no page a", "page": None},
        {"text": "x" * 300, "page": 1},
        {"text": "worse of page two", "page": 2},
        {"text": "no page b", "page": None},
    ]

    assert to_sources(chunks) == [
        {"page": 2, "excerpt": "best of page two"},
        {"page": None, "excerpt": "no page a"},
        {"page": 1, "excerpt": "x" * 240},
        {"page": None, "excerpt": "no page b"},
    ]
