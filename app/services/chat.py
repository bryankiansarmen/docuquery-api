from loguru import logger

from app.db.mongo import chat_history_collection
from app.errors import StorageUnavailable
from datetime import datetime, timezone

async def list_chat_sessions(document_id: str, tenant_id: str, limit: int = 50) -> list[dict]:
    """List distinct chat sessions for a tenant document, newest first."""
    if chat_history_collection is None:
        logger.warning("MongoDB unavailable, cannot list chat sessions")
        raise StorageUnavailable("MongoDB unavailable")

    pipeline = [
        {"$match": {"tenant_id": tenant_id, "document_id": document_id}},
        # Oldest first so the title is the question that opened the session.
        {"$sort": {"timestamp": 1}},
        {
            "$group": {
                "_id": "$session_id",
                "title": {"$first": "$question"},
                # Each stored turn holds a question and an answer.
                "message_count": {"$sum": 2},
                "updated_at": {"$last": "$timestamp"},
            }
        },
        {"$sort": {"updated_at": -1}},
        {"$limit": limit},
    ]

    try:
        cursor = chat_history_collection.aggregate(pipeline)
        raw = await cursor.to_list(length=limit)
    except Exception as e:
        logger.error(f"Failed to list chat sessions: {e}")
        raise StorageUnavailable("Failed to list chat sessions") from e

    def _iso(value):
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)

    return [
        {
            "session_id": item["_id"],
            "title": (item.get("title") or "").strip()[:120],
            "message_count": item.get("message_count", 0),
            "updated_at": _iso(item.get("updated_at")),
        }
        for item in raw
    ]


async def get_session_messages(document_id: str, tenant_id: str, session_id: str) -> list[dict]:
    """Return the full question/answer sequence for a tenant session, oldest first."""
    if chat_history_collection is None:
        logger.warning("MongoDB unavailable, cannot read session messages")
        raise StorageUnavailable("MongoDB unavailable")

    try:
        cursor = chat_history_collection.find(
            {"tenant_id": tenant_id, "document_id": document_id, "session_id": session_id},
            sort=[("timestamp", 1)],
        )
        turns = await cursor.to_list(length=None)
    except Exception as e:
        logger.error(f"Failed to read session messages: {e}")
        raise StorageUnavailable("Failed to read session messages") from e

    messages: list[dict] = []
    for turn in turns:
        if turn.get("question"):
            messages.append({"role": "user", "content": turn["question"]})
        if turn.get("answer"):
            messages.append({"role": "assistant", "content": turn["answer"],
                             "sources": turn.get("sources") or []})
    return messages


async def get_chat_history(document_id: str, tenant_id: str, session_id: str, limit: int = 10) -> list[dict]:
    """Return the latest turns of a tenant session, oldest first."""
    if chat_history_collection is None:
        logger.warning("MongoDB unavailable, cannot read chat history")
        raise StorageUnavailable("MongoDB unavailable")

    try:
        cursor = chat_history_collection.find(
            {"tenant_id": tenant_id, "document_id": document_id, "session_id": session_id},
            sort=[("timestamp", -1)],
            limit=limit
        )
        turns = await cursor.to_list(length=limit)
    except Exception as e:
        logger.error(f"Failed to read chat history: {e}")
        raise StorageUnavailable("Failed to read chat history") from e
    return list(reversed(turns))

async def save_chat_turn(
    document_id: str,
    tenant_id: str,
    session_id: str,
    question: str,
    answer: str,
    sources: list[dict] | None = None,
):
    if chat_history_collection is None:
        logger.warning("MongoDB unavailable, skipping chat history save")
        return

    await chat_history_collection.insert_one({
        "tenant_id": tenant_id,
        "document_id": document_id,
        "session_id": session_id,
        "question": question,
        "answer": answer,
        "sources": sources or [],
        "timestamp": datetime.now(timezone.utc)
    })