import os
import redis
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")

redis_client = None

try:
    if not REDIS_HOST:
        raise ValueError("REDIS_HOST is not set")
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        password=REDIS_PASSWORD,
        db=0,
        decode_responses=True,
        socket_connect_timeout=5,
        # Must stay above the worker's 5s blocking XREADGROUP; an equal timeout
        # turns idle reads into TimeoutError instead of an empty result.
        socket_timeout=15,
        health_check_interval=30,
    )
    redis_client.ping()
    logger.info(f"Connected to Redis at {REDIS_HOST}:{REDIS_PORT}")
except Exception as e:
    # Drop the half-initialized client: callers guard on ``redis_client is None``
    # to decide whether Redis is usable, so keeping a dead one produces 500s
    # instead of the intended graceful degradation.
    redis_client = None
    logger.warning(f"Could not connect to Redis: {e}. Caching disabled.")
