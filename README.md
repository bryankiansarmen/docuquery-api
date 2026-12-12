# DocuQuery API

## Pinecone migration

Both processes default to `VECTOR_BACKEND=chroma`. The alternate backend uses Pinecone's Documents REST API version `2026-07` with the existing HTTPX dependency. It requires a managed document index with exactly two ranking fields. Configure `embedding` as a 1,024-dimensional cosine dense vector and `sparse_embedding` as a sparse vector. On the Pinecone backend, new writes and queries use OpenRouter BGE-M3 and hosted pinecone-sparse-english-v0. Documents use passage embeddings and questions use query embeddings. The initial copy preserves the stored vectors. After hosted regeneration, set PINECONE_NAMESPACE_PREFIX on both the API and worker to the exact comparison_namespace_prefix from the successful run, including the trailing underscore.

Run from the API directory with the existing virtual environment. Use an approved source maintenance window or consistent snapshot for the final copy. Pause ingestion and semantic-cache writers and keep the target dedicated to this run. A preliminary dry-run is also useful for sizing. Review any rejected collection or record before proceeding.

```powershell
$snapshot = Join-Path $env:TEMP "docuquery-pinecone-v1.sqlite"
$baseline = Join-Path $env:TEMP "handbook-baseline.json"
.\.venv\Scripts\python.exe migrate_vectors.py --dry-run --snapshot $snapshot
```

The SQLite file contains private text, metadata and vectors. Keep it outside Git in a private directory. Retrying the same command resumes completed collections. A changed source manifest requires a fresh filename. Review record counts, bytes, schema compatibility, region and cost before provisioning. If stored SPLADE coordinates cannot be exported, the tool stops.

After approval, configure `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` and `PINECONE_INDEX_HOST` via environment. Inspect the explicitly chosen project and region. The CLI checks host, schema and initial emptiness and never creates an index.

```powershell
.\.venv\Scripts\python.exe migrate_vectors.py --copy --snapshot $snapshot
.\.venv\Scripts\python.exe migrate_vectors.py --verify --snapshot $snapshot --baseline $baseline
```

For the approved seven-record snapshot, pause writers and run `migrate_vectors.py --regenerate-hosted --snapshot $snapshot --baseline $baseline` from the virtual environment. It creates comparison namespaces on the existing index, checks the records, and replays the baseline. Review the generated answer and use the printed pc_sparse_v0_ prefix only after verification passes. Legacy SPLADE verification requires fastembed==0.9.1 on the migration machine only.

Copy checkpoints follow acknowledged upserts. Verification polls for visibility, compares every stored record, replays filters and checks the handbook result, cache behavior and latency. It reports gate failures with a nonzero exit. Keep the full verification output private. Use the same host/network used for the Chroma baseline. Only after acceptance, switch **both** API and worker to `VECTOR_BACKEND=pinecone` while writes are held. Restore the previous configuration to roll back the read-only pilot. After new writes, the old snapshot alone cannot serve the new data. Agree on the recovery window before enabling them.

A lightweight FastAPI application that allows users to upload PDF documents and ask questions about their content using OpenRouter-hosted LLMs, with hybrid search, persistent vector storage, and caching.

## Features
- **Asynchronous PDF Processing**: Documents are processed in the background using **Redis Streams** and a dedicated worker, ensuring fast API responses.
- **Hybrid Search (RRF)**: Combines **Splade sparse search** and **vector similarity search** using **Chroma Cloud** (Reciprocal Rank Fusion) for superior retrieval accuracy, de-duplicating related sections from the same document via GroupBy.
- **Semantic Vector Search**: Stores embeddings in **Chroma Cloud** (client-side OpenRouter `bge-m3` dense + server-side Splade sparse embeddings) for fast context retrieval.
- **Hybrid Caching System**:
  - **Exact Cache**: Redis-based caching for identical questions with SHA-256 hashing, 1hr TTL.
  - **Semantic Cache**: Chroma Cloud-based caching for semantically similar questions using a similarity score threshold of 0.3.
- **Persistent Chat History**: Stores user-bot interactions in **MongoDB** using `motor` for asynchronous access, with 10-turn conversation context.
- **Contextual Q&A**: Uses an OpenRouter chat model (configurable via `OPENROUTER_CHAT_MODEL`, default `deepseek/deepseek-chat`) to generate answers while maintaining conversation state across sessions.
- **Resilient Sessions**: Recovers active document metadata from Redis if the application restarts.
- **Duplicate Document Detection**: SHA-256 fingerprinting prevents re-processing the same document.
- **Per-Key Rate Limiting**: Redis-backed fixed-window rate limiting per `X-API-Key` (falls back to client IP) enforced directly in the API.

## Tech Stack
- **API Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Asynchronous)
- **Background Worker**: Python-based worker using Redis Streams for job orchestration.
- **Hybrid Search Engine**: [Chroma Cloud](https://www.trychroma.com/) (dense + sparse with RRF)
- **Vector Search Engine**: [Chroma Cloud](https://www.trychroma.com/)
- **Document Store & Chat History**: [MongoDB](https://www.mongodb.com/) (Motor + PyMongo drivers)
- **Caching & Job Status**: [Redis](https://redis.io/)
- **PDF Processing**: [PyMuPDF](https://pymupdf.readthedocs.io/)
- **AI Model**: [OpenRouter](https://openrouter.ai/) chat completions (default: `deepseek/deepseek-chat`)
- **Embedding Model**: [OpenRouter `BAAI/bge-m3`](https://openrouter.ai/baai/bge-m3) (dense) + Splade (sparse) via Chroma Cloud
- **Logger**: [Loguru](https://github.com/Delgan/loguru)
- **Containerization**: [Docker](https://www.docker.com/)
- **Deployment**: [Render](https://render.com/) (Web Service + Background Worker)

## Getting Started

### Prerequisites
- Python 3.10+
- Redis, MongoDB, and a Chroma Cloud account (see Environment Variables below)

### Run Locally
1. **Clone the repository**
   ```bash
   git clone https://github.com/yourname/docuquery-api.git
   cd docuquery-api
   ```

2. **Setup environment variables**
   ```bash
   cp .env.example .env
   # Open .env and add your OPENROUTER_API_KEY and APP_API_KEY
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the application**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
   The API will be available at `http://localhost:8000`.

### Admin Interface
- **FastAPI Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

## API Endpoints

| Method | Endpoint                        | Description                                           | Auth Required |
|--------|---------------------------------|-------------------------------------------------------|---------------|
| POST   | `/upload`                       | Upload a PDF document (Async - returns 202 + job_id)  | Yes           |
| GET    | `/upload/status/{job_id}`       | Check the processing status of a document             | Yes           |
| POST   | `/ask`                          | Ask a question about the uploaded document            | Yes           |
| GET    | `/documents`                    | List all uploaded documents metadata                  | Yes           |
| GET    | `/documents/{document_id}`      | Get specific document metadata                        | Yes           |

All endpoints require the `X-API-Key` header with the value of your `APP_API_KEY`.

Rate limits are enforced per `X-API-Key` (falling back to client IP) with a fixed window: **10 req/min** for `/upload`, **30 req/min** for `/ask`, and **60 req/min** for `/upload/status/*` and `/documents`. Set `RATE_LIMIT_ENABLED=false` to disable.

> [!TIP]
> Interactive API documentation (Swagger UI) is available at `http://localhost:8000/docs`.

## Environment Variables

| Variable              | Required | Description                                                                 |
|-----------------------|----------|-----------------------------------------------------------------------------|
| `OPENROUTER_API_KEY`  | **Yes**  | Your [OpenRouter API key](https://openrouter.ai/keys)                       |
| `OPENROUTER_CHAT_MODEL`| No      | Chat model for answer generation (default: `deepseek/deepseek-chat`)        |
| `OPENROUTER_EMBEDDING_MODEL`| No | Embedding model (default: `baai/bge-m3`)                      |
| `APP_API_KEY`         | **Yes**  | Secret key required for all endpoints (`X-API-Key` header)                  |
| `APP_API_KEYS`        | No       | Optional JSON mapping `{"tenant_id": "api_key", ...}`. When set, the tenant is derived from the `X-API-Key` and self-declared `X-Tenant-Id` headers are rejected |
| `MAX_UPLOAD_BYTES`    | No       | Maximum PDF upload size in bytes (default: 25MB)                            |
| `REDIS_HOST`          | No       | Hostname for Redis service (default: `redis` for Docker)                    |
| `REDIS_PORT`          | No       | Port for Redis service (default: `6379`)                                    |
| `RATE_LIMIT_ENABLED`   | No       | Per-key rate limiting (default: `true`)                                     |
| `WORKER_MAX_ATTEMPTS` | No       | Worker retries per job before marking it failed (default: `3`)              |
| `WORKER_CONCURRENCY`  | No       | Worker concurrency (default: `2`; use `1` on a 512 MB free instance)        |
| `WORKER_IN_PROCESS`   | No       | Run the worker inside the API process (default: `false`). Use this on free-tier hosts with no background worker |
| `CHROMA_HOST`         | No       | Chroma Cloud hostname (default: `api.trychroma.com`)                        |
| `CHROMA_PORT`         | No       | Chroma Cloud port (default: `443`)                                          |
| `CHROMA_API_KEY`      | **Yes**  | API key for your Chroma Cloud tenant                                        |
| `CHROMA_TENANT`       | **Yes**  | Chroma Cloud tenant ID (e.g. from the console SDK snippet)                  |
| `CHROMA_DATABASE`     | No       | Chroma Cloud database name (default: `docuquery`)                           |
| `MONGO_URL`           | No       | Explicit MongoDB connection string override (overrides composed URI)        |
| `MONGO_HOST`          | No       | MongoDB host (default: `mongodb`; Atlas uses e.g. `cluster0.xxx.mongodb.net`) |
| `MONGO_PORT`          | No       | MongoDB port (default: `27017`)                                             |
| `MONGO_SRV`           | No       | Use `mongodb+srv` scheme when `true` (Atlas DNS-based clusters)             |
| `MONGO_USERNAME`      | No       | MongoDB username; combined with `MONGO_PASSWORD` to build the connection URI |
| `MONGO_PASSWORD`      | No       | MongoDB password                                                            |
| `CHAT_HISTORY_TTL_DAYS`| No      | Chat history retention in days via a Mongo TTL index (default: `90`; `0` disables expiry) |

## Testing

### Unit & Integration Tests

The project uses `pytest` with heavy mocking so tests run in isolation without needing active container instances.

```bash
pytest -v tests/
```

Coverage threshold is enforced at 80% minimum via `pytest.ini`.

## Deployment

Deployed to [Render](https://render.com/) using a Dockerfile-based **Web Service** for the FastAPI app.

Two worker layouts are supported:

- **Separate worker (paid Render plan):** create a **Background Worker** service with the same repo, branch and environment, and set its start command to `python -m app.worker`. Do not set `WORKER_IN_PROCESS` there.
- **In-process worker (free plan):** set `WORKER_IN_PROCESS=true` and `WORKER_CONCURRENCY=1` on the web service. The worker starts on a daemon thread during API startup, so an upload wakes the service and is processed in the same instance. No background worker or extra cost. A mid-job spin-down can leave one entry pending; it is reclaimed when the service wakes again.

The `Dockerfile` exposes the app on port `8000`; set `PORT` and the environment variables in the Render dashboard. Keep `REDIS_*`, `VECTOR_BACKEND` and `PINECONE_*` identical across any processes you run; an environment group is the easiest way to prevent drift.

## Project Structure
```text
docuquery-api/
├── app/
│   ├── clients/         # External API clients
│   │   └── openrouter.py # OpenRouter API client (chat + bge-m3 embeddings)
│   ├── db/              # Database connection logic
│   │   ├── chroma.py    # Chroma Cloud client & schema
│   │   ├── mongo.py     # MongoDB client (motor + pymongo)
│   │   └── redis.py     # Redis client
│   ├── models/
│   │   └── schemas.py   # Pydantic models & JobStatus
│   ├── routes/
│   │   ├── ask.py       # /ask endpoint
│   │   ├── documents.py # /documents endpoints
│   │   └── upload.py    # /upload & /upload/status endpoints
│   ├── services/
│   │   ├── cache.py     # Redis exact-match caching
│   │   ├── chat.py      # MongoDB chat history
│   │   ├── document.py  # Document metadata service (MongoDB)
│   │   ├── llm.py       # Prompt building & OpenRouter answer generation
│   │   ├── pdf.py       # PDF text extraction & chunking
│   │   ├── store.py     # In-memory document store
│   │   ├── stream.py    # Redis Stream job orchestration
│   │   └── vector.py    # Chroma Cloud hybrid search & semantic cache
│   ├── dependencies.py  # Shared FastAPI dependencies (API key auth)
│   ├── main.py          # FastAPI entry point with lifespan
│   ├── rate_limit.py    # Redis-backed per-key rate limiting
│   └── worker.py        # Background PDF processing worker
├── tests/               # Unit & Integration test suite
│   ├── db/              # Database interaction tests
│   ├── routes/          # API endpoint tests
│   ├── services/        # Service logic tests
│   ├── conftest.py      # Shared mocks & fixtures
│   ├── test_dependencies.py
│   ├── test_rate_limit.py
│   └── test_worker_integration.py # E2E background worker test
├── logs/                # Application log files (Loguru, 1-day rotation)
├── Dockerfile           # Docker configuration (python:3.14)
├── requirements.txt     # Python dependencies
├── pytest.ini           # Pytest configuration
├── .env.example         # Environment variable template
└── README.md            # You are here
```
