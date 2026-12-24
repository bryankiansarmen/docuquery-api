# DocuQuery API

A lightweight FastAPI application that allows users to upload PDF documents and ask questions about their content using OpenRouter-hosted LLMs, with hybrid search, persistent vector storage, and caching.

## Vector storage

Document chunks and semantic-cache entries live in a managed Pinecone index using the Pinecone Documents REST API (`2026-07`). The application expects the index to already exist; it does not create or change the index schema. The index needs exactly two ranking fields:

- `embedding`: a 1,024-dimensional cosine dense vector.
- `sparse_embedding`: a sparse vector.

Writes and queries use OpenRouter `BAAI/bge-m3` for dense embeddings and Pinecone's hosted `pinecone-sparse-english-v0` model for sparse embeddings. Documents are embedded as passages and questions as queries. Data is stored in tenant namespaces prefixed with `PINECONE_NAMESPACE_PREFIX`; keep that value identical for the API and worker.

## Features
- **Asynchronous PDF Processing**: Documents are processed in the background using **Redis Streams** and a dedicated worker, ensuring fast API responses.
- **Hybrid Search (RRF)**: Combines **sparse keyword search** and **dense vector similarity search** using **Pinecone** (Reciprocal Rank Fusion) to pick the best passages of a document.
- **Semantic Vector Search**: Stores embeddings in **Pinecone** (OpenRouter `bge-m3` dense + hosted sparse embeddings) for fast context retrieval.
- **Hybrid Caching System**:
  - **Exact Cache**: Redis-based caching for identical questions with SHA-256 hashing, 1hr TTL.
  - **Semantic Cache**: Pinecone-based caching for semantically similar questions using a similarity score threshold of 0.95 (`SEMANTIC_CACHE_MIN_SCORE`). Questions with different numbers never share an answer.
  - Both caches are only used for the first question of a conversation, because a follow-up depends on what came before.
- **Persistent Chat History**: Stores user-bot interactions in **MongoDB** using `motor` for asynchronous access, with 10-turn conversation context.
- **Contextual Q&A**: Uses an OpenRouter chat model (configurable via `OPENROUTER_CHAT_MODEL`, default `deepseek/deepseek-chat`) to generate answers while maintaining conversation state across sessions.
- **Streaming Answers**: `/ask/stream` sends the answer while the model writes it.
- **Page References**: Answers list the passages they used, with page numbers. Documents processed before page numbers were stored have `page: null`.
- **Active Document**: With an empty `document_id`, a question is about the document processed last (kept in Redis).
- **Duplicate Document Detection**: SHA-256 fingerprinting prevents re-processing the same document.
- **Rate Limiting**: Redis-backed fixed-window limits for each visitor of the web app and for all of them together, enforced directly in the API.

## Tech Stack
- **API Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Asynchronous)
- **Background Worker**: Python-based worker using Redis Streams for job orchestration.
- **Hybrid Search Engine**: [Pinecone](https://www.pinecone.io/) (dense + sparse with RRF)
- **Vector Search Engine**: [Pinecone](https://www.pinecone.io/)
- **Document Store & Chat History**: [MongoDB](https://www.mongodb.com/) (Motor + PyMongo drivers)
- **Caching & Job Status**: [Redis](https://redis.io/)
- **PDF Processing**: [PyMuPDF](https://pymupdf.readthedocs.io/)
- **AI Model**: [OpenRouter](https://openrouter.ai/) chat completions (default: `deepseek/deepseek-chat`)
- **Embedding Model**: [OpenRouter `BAAI/bge-m3`](https://openrouter.ai/baai/bge-m3) (dense) + Pinecone hosted `pinecone-sparse-english-v0` (sparse)
- **Logger**: [Loguru](https://github.com/Delgan/loguru)
- **Containerization**: [Docker](https://www.docker.com/)
- **Deployment**: [Render](https://render.com/) (Web Service + Background Worker)

## Getting Started

### Prerequisites
- Python 3.10+
- Redis, MongoDB, and a Pinecone account with a document index (see Environment Variables below)

### Run Locally
1. **Clone the repository**
   ```bash
   git clone https://github.com/bryankiansarmen/docuquery-api.git
   cd docuquery-api
   ```

2. **Setup environment variables**
   ```bash
   cp .env.example .env
   # Open .env and fill in the OpenRouter, Pinecone, MongoDB and Redis values and APP_API_KEY
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install test dependencies (optional)**
   ```bash
   pip install -r requirements-dev.txt
   ```

5. **Start the application**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
   The API will be available at `http://localhost:8000`.

6. **Start the worker** in a second terminal, or uploads stay queued
   ```bash
   python -m app.worker
   ```
   Alternatively, set `WORKER_IN_PROCESS=true` to run it inside the API.

### Admin Interface
- **FastAPI Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

## API Endpoints

| Method | Endpoint                        | Description                                           | Auth Required |
|--------|---------------------------------|-------------------------------------------------------|---------------|
| POST   | `/upload`                       | Upload a PDF document (Async - returns 202 + job_id)  | Yes           |
| GET    | `/upload/status/{job_id}`       | Check the processing status of a document             | Yes           |
| POST   | `/ask`                          | Ask a question about the uploaded document            | Yes           |
| POST   | `/ask/stream`                   | Ask a question and receive the answer as it is written | Yes          |
| GET    | `/documents`                    | List all uploaded documents metadata                  | Yes           |
| GET    | `/documents/{document_id}`      | Get specific document metadata                        | Yes           |
| GET    | `/sessions?document_id=`        | List the conversations about a document               | Yes           |
| GET    | `/sessions/{session_id}?document_id=` | Get the messages of a conversation              | Yes           |
| GET    | `/health`                       | Check the Redis and MongoDB connections               | No            |

All endpoints except `/health` require the `X-API-Key` header with the value of your `APP_API_KEY`.

Rate limits use a fixed window. The shared limit counts everything sent with one `X-API-Key` (or, without a key, from one IP address). The web app uses one key for all its visitors, so it also sends each visitor's address as `X-Visitor-Ip`, and the API then limits each visitor too:

| Endpoints | Each visitor | Shared |
|-----------|--------------|--------|
| `/ask` and `/ask/stream` together | 10 per minute, 100 per day | 30 per minute |
| `/upload` | 5 per minute, 20 per day | 10 per minute |
| `/upload/status/*` | 240 per minute | 1,200 per minute |
| Each `/documents` and `/sessions` endpoint | 60 per minute | 600 per minute |

A refused request gets a 429 with a `Retry-After` header, and does not count towards the other limits. Days start at midnight UTC. People behind one internet connection, such as an office, count as one visitor. Addresses are only stored as keyed hashes that expire with the window. Requests without `X-Visitor-Ip` only have the shared limit. Set `RATE_LIMIT_ENABLED=false` to disable all of this.

### Streaming answers

`/ask/stream` takes the same request as `/ask` and replies with server-sent events:

| Event   | Data                                                                                  |
|---------|---------------------------------------------------------------------------------------|
| `delta` | `{"text": "..."}`, the next piece of the answer                                       |
| `done`  | `answer`, `session_id`, `source_file`, `timestamp`, `cache_type` and `sources` (each with a `page` and an `excerpt`) |
| `error` | `{"detail": "..."}`, when the answer could not be completed                           |

The stream ends after `done` or `error`. An answer is only saved once it is complete, or cut short by `MAX_ANSWER_TOKENS`. A cut-short answer ends with a note and is not cached.

> [!TIP]
> Interactive API documentation (Swagger UI) is available at `http://localhost:8000/docs`.

## Environment Variables

| Variable              | Required | Description                                                                 |
|-----------------------|----------|-----------------------------------------------------------------------------|
| `OPENROUTER_API_KEY`  | **Yes**  | Your [OpenRouter API key](https://openrouter.ai/keys)                       |
| `OPENROUTER_CHAT_MODEL`| No      | Chat model for answer generation (default: `deepseek/deepseek-chat`)        |
| `OPENROUTER_EMBEDDING_MODEL`| No | Embedding model (default: `baai/bge-m3`)                      |
| `APP_API_KEY`         | **Yes**  | Secret key required for all endpoints (`X-API-Key` header)                  |
| `APP_API_KEYS`        | No       | Optional JSON mapping `{"tenant_id": "api_key", ...}`. When set, the tenant is derived from the `X-API-Key` and the `X-Tenant-Id` header is ignored. Invalid JSON aborts startup |
| `CORS_ORIGINS`        | No       | Comma-separated browser origins allowed to call the API directly. Empty by default; the web app proxies server-side |
| `MAX_UPLOAD_BYTES`    | No       | Maximum PDF upload size in bytes (default: `4194304`, 4 MB). The web app has its own limit of 4 MB |
| `MAX_PDF_PAGES`       | No       | Most pages in one PDF (default: `300`)                                      |
| `MAX_PDF_CHARS`       | No       | Most characters of text in one PDF (default: `2000000`)                     |
| `MAX_ANSWER_TOKENS`   | No       | Longest answer in tokens (default: `4000`). Includes reasoning tokens, so raise it for a reasoning model |
| `MAX_CONTEXT_CHARS`   | No       | Characters of document text sent to the model per question (default: `40000`). Does not cover the chat history |
| `ANSWER_DEADLINE_SECONDS` | No   | Longest time one answer may take (default: `120`)                           |
| `SEMANTIC_CACHE_MIN_SCORE` | No  | Minimum similarity (0-1) for reusing the answer to a reworded question (default: `0.95`) |
| `SEMANTIC_CACHE_TTL_SECONDS` | No | How long those answers are reused (default: `2592000`, 30 days)            |
| `REDIS_HOST`          | No       | Hostname for Redis service (default: `redis` for Docker)                    |
| `REDIS_PORT`          | No       | Port for Redis service (default: `6379`)                                    |
| `REDIS_PASSWORD`      | No       | Password for Redis                                                          |
| `RATE_LIMIT_ENABLED`   | No       | Rate limiting (default: `true`)                                            |
| `VISITOR_QUESTIONS_PER_MINUTE` | No | Questions each visitor may ask per minute (default: `10`)                |
| `VISITOR_QUESTIONS_PER_DAY` | No | Questions each visitor may ask per day (default: `100`)                     |
| `VISITOR_UPLOADS_PER_MINUTE` | No | Uploads each visitor may start per minute (default: `5`)                   |
| `VISITOR_UPLOADS_PER_DAY` | No   | Uploads each visitor may start per day (default: `20`)                      |
| `WORKER_MAX_ATTEMPTS` | No       | Worker retries per job before marking it failed (default: `3`)              |
| `WORKER_CONCURRENCY`  | No       | Worker concurrency (default: `2`; use `1` on a 512 MB free instance)        |
| `WORKER_IN_PROCESS`   | No       | Run the worker inside the API process (default: `false`). Use this on free-tier hosts with no background worker |
| `PENDING_RECLAIM_MIN_IDLE_MS` | No | Idle time before a pending job is reclaimed (default: `900000`, 15 minutes) |
| `WORKER_RECLAIM_INTERVAL_SECONDS` | No | How often the worker scans for abandoned jobs (default: `60`) |
| `PINECONE_API_KEY`    | **Yes**  | Pinecone API key                                                            |
| `PINECONE_INDEX_HOST` | **Yes**  | Managed Pinecone document index host (e.g. `index-xxxx.svc.region.pinecone.io`) |
| `PINECONE_NAMESPACE_PREFIX` | **Yes** | Namespace prefix created by the hosted migration run (starts with `pc_sparse_v0_`) |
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
pip install -r requirements-dev.txt
pytest -v tests/
```

Coverage threshold is enforced at 80% minimum via `pytest.ini`. Pinecone and the LLM client are mocked globally, so tests never call live providers.

## Deployment

Deployed to [Render](https://render.com/) using a Dockerfile-based **Web Service** for the FastAPI app.

Two worker layouts are supported:

- **Separate worker (paid Render plan):** create a **Background Worker** service with the same repo, branch and environment, and set its start command to `python -m app.worker`. Do not set `WORKER_IN_PROCESS` there.
- **In-process worker (free plan):** set `WORKER_IN_PROCESS=true` and `WORKER_CONCURRENCY=1` on the web service. The worker starts on a daemon thread during API startup, so an upload wakes the service and is processed in the same instance. No background worker or extra cost. A mid-job spin-down can leave one entry pending; it is reclaimed when the service wakes again.

The `Dockerfile` exposes the app on port `8000`; set `PORT` and the environment variables in the Render dashboard. Keep `REDIS_*` and `PINECONE_*` identical across any processes you run; an environment group is the easiest way to prevent drift.

When you deploy a new version:

- Deploy the API and a separate worker together, and before the web app. To roll back, revert the web app first.
- Any proxy in front of the API must not buffer `/ask/stream`, or answers arrive all at once. It must also accept requests slightly larger than `MAX_UPLOAD_BYTES`.
- If the web app is public, set a spending limit in OpenRouter: every visitor uses your credit.

## Project Structure
```text
docuquery-api/
├── app/
│   ├── clients/         # External API clients
│   │   └── openrouter.py # OpenRouter API client (chat + bge-m3 embeddings)
│   ├── db/              # Database connection logic
│   │   ├── mongo.py     # MongoDB client (motor + pymongo)
│   │   ├── pinecone.py  # Pinecone Documents REST client
│   │   └── redis.py     # Redis client
│   ├── models/
│   │   └── schemas.py   # Pydantic models & JobStatus
│   ├── routes/
│   │   ├── ask.py       # /ask & /ask/stream endpoints
│   │   ├── documents.py # /documents endpoints
│   │   ├── sessions.py  # /sessions endpoints
│   │   └── upload.py    # /upload & /upload/status endpoints
│   ├── services/
│   │   ├── answering.py # The steps from question to answer
│   │   ├── cache.py     # Redis exact-match caching
│   │   ├── chat.py      # MongoDB chat history
│   │   ├── document.py  # Document metadata service (MongoDB)
│   │   ├── llm.py       # Prompt building & OpenRouter answer generation
│   │   ├── pdf.py       # PDF text extraction & chunking
│   │   ├── pinecone_vector.py # Pinecone hybrid search & semantic cache
│   │   └── stream.py    # Redis Stream job orchestration
│   ├── dependencies.py  # Shared FastAPI dependencies (API key auth)
│   ├── errors.py        # Shared storage error
│   ├── main.py          # FastAPI entry point with lifespan
│   ├── rate_limit.py    # Redis-backed rate limiting
│   └── worker.py        # Background PDF processing worker
├── tests/               # Unit & Integration test suite
│   ├── clients/         # OpenRouter client tests
│   ├── db/              # Database interaction tests
│   ├── routes/          # API endpoint tests
│   ├── services/        # Service logic tests
│   ├── conftest.py      # Shared mocks & fixtures
│   ├── test_dependencies.py
│   ├── test_rate_limit.py
│   └── test_worker_integration.py # E2E background worker test
├── logs/                # Application log files (Loguru, 1-day rotation)
├── Dockerfile           # Docker configuration (python:3.12-slim)
├── requirements.txt     # Runtime Python dependencies
├── requirements-dev.txt # Test-only dependencies
├── pytest.ini           # Pytest configuration
├── .env.example         # Environment variable template
└── README.md            # You are here
```
