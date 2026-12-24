from unittest.mock import MagicMock

from app.clients import openrouter as or_mod
from app.clients.openrouter import embed_texts


def _fake_embed_client(indexes, mocker):
    mock_embed = MagicMock()
    mock_embed.data = [
        MagicMock(index=i, embedding=[float(i), float(i + 1)]) for i in indexes
    ]
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = mock_embed
    mocker.patch.object(or_mod, "_embedding_client", mock_client)
    return mock_client


def test_embed_texts_returns_in_input_order(mocker):
    # OpenRouter may return embeddings out of order; embed_texts should re-order.
    _fake_embed_client([1, 0, 2], mocker)

    result = embed_texts(["a", "b", "c"])

    assert result == [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]


def test_embed_texts_empty(mocker):
    result = embed_texts([])
    assert result == []


def test_embed_texts_uses_embedding_model(mocker):
    mock_client = _fake_embed_client([0], mocker)

    embed_texts(["a"])

    _, kwargs = mock_client.embeddings.create.call_args
    assert kwargs["model"] == or_mod.OPENROUTER_EMBEDDING_MODEL
    assert kwargs["input"] == ["a"]


def test_chat_client_is_async_with_timeout_and_retries(mocker):
    async_cls = mocker.patch("openai.AsyncOpenAI")
    mocker.patch.object(or_mod, "openrouter_client", None)

    assert or_mod.get_chat_client() is async_cls.return_value
    async_cls.assert_called_once_with(
        api_key=or_mod.OPENROUTER_API_KEY,
        base_url=or_mod.OPENROUTER_BASE_URL,
        timeout=60,
        max_retries=2,
    )


def test_embedding_client_is_sync_with_timeout(mocker):
    sync_cls = mocker.patch("openai.OpenAI")
    mocker.patch.object(or_mod, "_embedding_client", None)

    assert or_mod.get_embedding_client() is sync_cls.return_value
    sync_cls.assert_called_once_with(
        api_key=or_mod.OPENROUTER_API_KEY,
        base_url=or_mod.OPENROUTER_BASE_URL,
        timeout=30,
    )
