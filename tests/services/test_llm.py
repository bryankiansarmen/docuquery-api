from unittest.mock import MagicMock

import pytest

from app.services.llm import build_messages, generate_answer, stream_answer


def _piece(content):
    return MagicMock(choices=[MagicMock(delta=MagicMock(content=content))])


class FakeStream:
    """Mirrors the parts of openai.AsyncStream that stream_answer relies on."""

    def __init__(self, items):
        self.items = items
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.closed = True

    async def __aiter__(self):
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            yield item


def test_build_messages_separates_rules_from_document_text():
    system, user = build_messages("What is X?", [{"text": "alpha", "page": 3}, {"text": "beta", "page": None}],
                                  [{"question": "q0", "answer": "a0"}])
    assert system["role"] == "system" and "alpha" not in system["content"]
    assert "untrusted" in system["content"]
    assert user["role"] == "user"
    assert "[Page 3]\nalpha" in user["content"]
    assert "[Page None]" not in user["content"] and "beta" in user["content"]
    assert "q0" in user["content"] and "What is X?" in user["content"]
    assert "<context>" in user["content"] and "<history>" in user["content"]


def test_build_messages_omits_history_when_there_is_none():
    _, user = build_messages("What is X?", [{"text": "alpha", "page": 1}], [])
    assert "<history>" not in user["content"]


async def test_stream_answer_skips_empty_pieces(mock_chat_client):
    stream = FakeStream([_piece("Hel"), _piece(None), _piece("lo"), MagicMock(choices=[])])
    create = mock_chat_client.chat.completions.create
    create.return_value = stream

    assert [p async for p in stream_answer("q", [], [], mock_chat_client)] == ["Hel", "lo"]
    assert create.call_args.kwargs["stream"] is True
    assert create.call_args.kwargs["model"] == "deepseek/deepseek-chat"
    assert create.call_args.kwargs["messages"] == build_messages("q", [], [])
    assert stream.closed


async def test_stream_answer_closes_stream_when_consumer_stops_early(mock_chat_client):
    stream = FakeStream([_piece("Hel"), _piece("lo")])
    mock_chat_client.chat.completions.create.return_value = stream

    answer = stream_answer("q", [], [], mock_chat_client)
    assert await anext(answer) == "Hel"
    assert not stream.closed
    await answer.aclose()

    assert stream.closed


async def test_stream_answer_propagates_errors_and_closes_stream(mock_chat_client):
    stream = FakeStream([_piece("Hel"), RuntimeError("model failed")])
    mock_chat_client.chat.completions.create.return_value = stream

    pieces = []
    with pytest.raises(RuntimeError, match="model failed"):
        async for piece in stream_answer("q", [], [], mock_chat_client):
            pieces.append(piece)

    assert pieces == ["Hel"]
    assert stream.closed


def test_generate_answer_sends_built_messages():
    client = MagicMock()
    client.chat.completions.create.return_value.choices[0].message.content = "An answer"
    chunks = [{"text": "alpha", "page": 2}]

    assert generate_answer("Question", chunks, [], client) == "An answer"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "deepseek/deepseek-chat"
    assert kwargs["messages"] == build_messages("Question", chunks, [])
