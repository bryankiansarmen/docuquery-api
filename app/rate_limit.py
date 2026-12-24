import asyncio, hashlib, ipaddress, os, time
from collections.abc import Sequence
from fastapi import Request, HTTPException
from loguru import logger
from app.db.redis import redis_client

RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() != "false"

MINUTE = 60
DAY = 86400

# What one visitor of the web app may do, as (limit, window in seconds).
VISITOR_QUESTIONS = [
    (int(os.getenv("VISITOR_QUESTIONS_PER_MINUTE", "10")), MINUTE),
    (int(os.getenv("VISITOR_QUESTIONS_PER_DAY", "100")), DAY),
]
VISITOR_UPLOADS = [
    (int(os.getenv("VISITOR_UPLOADS_PER_MINUTE", "5")), MINUTE),
    (int(os.getenv("VISITOR_UPLOADS_PER_DAY", "20")), DAY),
]

# Increment and set the TTL in one atomic operation, so a crash between the two
# cannot leave a counter that never expires.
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


def _visitor(request: Request) -> str | None:
    """The network address of the web app's visitor, if the web app sent one.

    Only holders of the API key get this far, so the header can be trusted as much
    as they are.
    """
    try:
        address = ipaddress.ip_address(request.headers.get("X-Visitor-Ip", ""))
    except ValueError:
        return None
    if address.version == 4:
        return str(address)
    if address.ipv4_mapped:
        return str(address.ipv4_mapped)
    # A home connection has a whole /64, so single IPv6 addresses mean nothing.
    return str(ipaddress.ip_network((address.packed, 64), strict=False))


def _mask(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _refusal(is_visitor: bool, window: int, retry_after: int) -> HTTPException:
    if is_visitor and window == DAY:
        detail = "You have reached the daily limit. Please try again tomorrow."
    elif is_visitor:
        detail = "You are going a little fast. Please try again in a minute."
    else:
        detail = "Too many people are using this right now. Please try again in a minute."
    return HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry_after)})


def _check(counters: list[tuple[str, int, int, bool]]) -> HTTPException | None:
    """Count the request in each (key, limit, window, is_visitor) until one refuses it."""
    now = int(time.time())
    counted = []
    for name, limit, window, is_visitor in counters:
        # The window is part of the key: every counter starts at zero in the next one.
        key = f"{name}:{window}:{now // window}"
        if redis_client.eval(_RATE_LIMIT_SCRIPT, 1, key, window) > limit:
            # A refused request must not use up the allowances that had room for it.
            for earlier in counted:
                redis_client.decr(earlier)
            return _refusal(is_visitor, window, window - now % window)
        counted.append(key)
    return None


def rate_limit(
    limit: int,
    window_seconds: int = MINUTE,
    visitor: Sequence[tuple[int, int]] = (),
    scope: str | None = None,
):
    """Fixed-window rate limiter keyed by API key (falls back to client IP).

    ``visitor`` adds (limit, window) pairs for each visitor of the web app, checked
    first, so that one visitor cannot use up what they all share. Routes with the
    same ``scope`` count together; by default each route counts on its own.
    """
    async def dependency(request: Request):
        if not RATE_LIMIT_ENABLED:
            return
        if redis_client is None:
            logger.warning("Redis unavailable, skipping rate limit")
            return

        identifier = _identifier(request)
        # Bucket on the route template (e.g. /documents/{document_id}), not the
        # concrete path, so varying a path id cannot mint a fresh budget.
        request_scope = getattr(request, "scope", None)
        route = request_scope.get("route") if isinstance(request_scope, dict) else None
        name = scope or getattr(route, "path", None) or request.url.path
        # Never place the raw API key in Redis; a short hash is enough to
        # distinguish callers and cannot be replayed as a credential.
        counters = [(f"rate-limit:{name}:{_mask(identifier)}", limit, window_seconds, False)]
        address = _visitor(request)
        if address:
            # Addresses are few enough to guess from a plain hash; the API key prevents that.
            visitor_key = f"rate-limit:{name}:visitor:{_mask(f'{identifier}:{address}')}"
            counters = [(visitor_key, *pair, True) for pair in visitor] + counters

        try:
            # Redis client is synchronous; offload so we don't block the loop.
            refusal = await asyncio.to_thread(_check, counters)
        except Exception as e:
            # Never log the raw API key - log a hash of it instead.
            logger.warning(f"Rate limit check failed for key {_mask(identifier)}: {e}")
            return
        if refusal:
            raise refusal

    return dependency
