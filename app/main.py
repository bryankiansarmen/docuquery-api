from contextlib import asynccontextmanager
import asyncio
import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.routes import upload, ask, documents, sessions
from dotenv import load_dotenv
from loguru import logger
from app.db.mongo import document_metadata_collection, chat_history_collection
from app.db.redis import redis_client
from app.errors import STORAGE_UNAVAILABLE_DETAIL, StorageUnavailable
from app.services.stream import create_consumer_group

load_dotenv()

CHAT_HISTORY_TTL_DAYS = int(os.getenv("CHAT_HISTORY_TTL_DAYS", "90"))
WORKER_IN_PROCESS = os.getenv("WORKER_IN_PROCESS", "false").strip().lower() in {
    "1", "true", "yes", "on",
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        # Create MongoDB indexes
        if document_metadata_collection is not None:
            # Drop the legacy single-field unique index (document_id was globally
            # unique); the same file may now exist per-tenant.
            try:
                await document_metadata_collection.drop_index("document_id_1")
            except Exception:
                pass
            await document_metadata_collection.create_index(
                [("document_id", 1), ("user_id", 1)], unique=True
            )
            await document_metadata_collection.create_index(
                [("uploaded_at", -1)]
            )
            logger.info("Indexes created for document_metadata_collection")

        if chat_history_collection is not None:
            await chat_history_collection.create_index(
                [("tenant_id", 1), ("document_id", 1), ("session_id", 1), ("timestamp", -1)]
            )
            if CHAT_HISTORY_TTL_DAYS > 0:
                await chat_history_collection.create_index(
                    [("timestamp", 1)], expireAfterSeconds=CHAT_HISTORY_TTL_DAYS * 86400
                )
            logger.info("Indexes created for chat_history_collection")

        # Initialize Redis consumer group
        await asyncio.to_thread(create_consumer_group)

    except Exception as e:
        logger.error(f"Startup tasks failed: {e}")

    # Free-tier deployments have no separate background worker, so the web
    # service hosts it. Leave this off when a dedicated worker runs.
    if WORKER_IN_PROCESS:
        from app.worker import start_worker_thread
        start_worker_thread()

    yield
    logger.info("Application cleanup complete")

app = FastAPI(title="DocuQuery API", lifespan=lifespan)

LOG_DIR = os.getenv("LOG_DIR", "/tmp/logs" if os.getenv("RENDER") else "logs")
logger.add(
    os.path.join(LOG_DIR, "app.log"),
    rotation="1 day",
    retention="7 days",
    level="INFO",
    diagnose=False,  # tracebacks must not print variables, which hold user text
)

# The web app proxies API calls server-side, so browsers never need CORS. Only
# add the middleware when an operator explicitly lists trusted origins.
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

@app.exception_handler(StorageUnavailable)
async def storage_unavailable_handler(request: Request, exc: StorageUnavailable):
    return JSONResponse(
        status_code=503,
        content={"detail": STORAGE_UNAVAILABLE_DETAIL},
    )

app.include_router(upload.router)
app.include_router(ask.router)
app.include_router(documents.router)
app.include_router(sessions.router)

@app.get("/health")
async def health_check():
    checks = {"redis": "unavailable", "mongo": "unavailable"}

    if redis_client is not None:
        try:
            await asyncio.to_thread(redis_client.ping)
            checks["redis"] = "ok"
        except Exception:
            pass

    if document_metadata_collection is not None:
        try:
            await document_metadata_collection.database.command("ping")
            checks["mongo"] = "ok"
        except Exception:
            pass

    healthy = all(value == "ok" for value in checks.values())
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "healthy" if healthy else "degraded", "checks": checks},
    )