import hashlib, json
from datetime import datetime, date
from loguru import logger
from app.db.redis import redis_client
from app.errors import StorageUnavailable

DEFAULT_TENANT = "default"


def _json_default(obj):
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    return str(obj)


def _dumps(value) -> str:
    return json.dumps(value, default=_json_default)


def create_answer_key(question: str, document_id: str, tenant_id: str | None = None) -> str:
    # "v2" keeps entries from the older string format from ever being read.
    return hashlib.sha256(
        json.dumps(["v2", tenant_id or DEFAULT_TENANT, document_id, question]).encode()
    ).hexdigest()

def is_source_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)

def get_answer_cache(key: str) -> dict | None:
    if not redis_client: return None
    try:
        value = redis_client.get(key)
        cached = json.loads(value) if value else None
        if (isinstance(cached, dict) and isinstance(cached.get("answer"), str)
                and is_source_list(cached.get("sources"))):
            return cached
        return None
    except Exception as e:
        logger.error(f"Redis cache read error: {e}")
        return None

def save_answer_cache(key: str, value: dict):
    if not redis_client: return
    try:
        redis_client.setex(key, 3600, _dumps(value))
    except Exception as e:
        logger.error(f"Redis cache write error: {e}")

def get_document_metadata(document_id: str, tenant_id: str | None = None) -> dict | None:
    if not redis_client: return None
    try:
        value = redis_client.get(f"document:{tenant_id or DEFAULT_TENANT}:{document_id}")
        return json.loads(value) if value else None
    except Exception as e:
        logger.warning(f"Redis document metadata read error: {e}")
        return None

def save_document_metadata(document_id: str, meta: dict, tenant_id: str | None = None):
    if not redis_client: return
    try:
        tenant = tenant_id or DEFAULT_TENANT
        redis_client.set(f"document:{tenant}:{document_id}", _dumps(meta))
        redis_client.set(f"active_document:{tenant}", _dumps(meta))
        logger.debug(f"Saved document metadata to Redis: {document_id}")
    except Exception as e:
        logger.error(f"Redis document metadata write error: {e}")

def get_active_document(tenant_id: str | None = None) -> dict | None:
    if not redis_client:
        logger.warning("Redis unavailable, cannot read the active document")
        raise StorageUnavailable("Redis unavailable")
    try:
        value = redis_client.get(f"active_document:{tenant_id or DEFAULT_TENANT}")
        return json.loads(value) if value else None
    except Exception as e:
        logger.error(f"Redis active document read error: {e}")
        raise StorageUnavailable("Failed to read the active document") from e
