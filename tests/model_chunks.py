from openai.types.chat import ChatCompletionChunk


def model_chunk(content=None, finish_reason=None, **fields):
    """One streamed chunk as OpenRouter sends it.

    ``construct`` skips validation, as the client itself does, so values OpenAI
    does not define (such as the finish reason "error") get through.
    """
    return ChatCompletionChunk.construct(**{
        "id": "gen-1", "object": "chat.completion.chunk", "created": 1, "model": "deepseek/deepseek-chat",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                     "finish_reason": finish_reason}],
    } | fields)


def model_reply(*texts, finish_reason="stop"):
    """All chunks of one answer. OpenRouter repeats the finish reason next to the usage."""
    usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    return [
        *(model_chunk(text) for text in texts),
        model_chunk("", finish_reason),
        model_chunk("", finish_reason, usage=usage),
    ]
