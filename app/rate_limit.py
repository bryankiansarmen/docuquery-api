import asyncio, hashlib, os
from fastapi import Request, HTTPException
from loguru import logger
from app.db.redis import redis_client

RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() != "false"

# Increment and set the fixed-window TTL in one atomic operation, so a crash
# between the two cannot leave a counter that never expires.
_RATE_LIMIT_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
  redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return current
"""


def _identifier(request: Request) -> str:
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return api_key
    if request.client:
        return request.client.host
    return "anonymous"


def _mask(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def rate_limit(limit: int, window_seconds: int = 60):
    """Fixed-window rate limiter keyed by API key (falls back to client IP)."""
    async def dependency(request: Request):
        if not RATE_LIMIT_ENABLED:
            return
        if redis_client is None:
            logger.warning("Redis unavailable, skipping rate limit")
            return

        identifier = _identifier(request)
        # Bucket on the route template (e.g. /documents/{document_id}), not the
        # concrete path, so varying a path id cannot mint a fresh budget.
        scope = getattr(request, "scope", None)
        route = scope.get("route") if isinstance(scope, dict) else None
        route_path = getattr(route, "path", None) or request.url.path
        # Never place the raw API key in Redis; a short hash is enough to
        # distinguish callers and cannot be replayed as a credential.
        redis_key = f"rate-limit:{route_path}:{_mask(identifier)}"

        try:
            # Redis client is synchronous; offload so we don't block the loop.
            current = await asyncio.to_thread(
                redis_client.eval, _RATE_LIMIT_SCRIPT, 1, redis_key, window_seconds
            )
            if current > limit:
                raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
        except HTTPException:
            raise
        except Exception as e:
            # Never log the raw API key - log a hash of it instead.
            logger.warning(f"Rate limit check failed for key {_mask(identifier)}: {e}")

    return dependency
