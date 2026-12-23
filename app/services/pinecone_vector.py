import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

from app.clients.openrouter import OPENROUTER_EMBEDDING_MODEL, embed_texts
from app.db.pinecone import DENSE_MODEL, batches, get_index, make_document

NAMESPACE_PREFIX = os.getenv("PINECONE_NAMESPACE_PREFIX", "")
if not NAMESPACE_PREFIX.startswith("pc_sparse_v0_"):
    raise ValueError("PINECONE_NAMESPACE_PREFIX must start with 'pc_sparse_v0_'")

SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", str(30 * 86400)))


class VectorSearchError(RuntimeError):
    """Raised when the vector store cannot answer a search request."""


def _embed(texts, input_type="passage"):
    if OPENROUTER_EMBEDDING_MODEL != DENSE_MODEL:
        raise ValueError("Configured dense model differs from the verified index")
    dense = embed_texts(texts, model=DENSE_MODEL)
    sparse = get_index().embed_sparse(texts, input_type)
    if len(dense) != len(texts) or len(sparse) != len(texts):
        raise ValueError("Embedding response count mismatch")
    return list(zip(dense, sparse, strict=True))


def grouped_ranks(dense_hits, sparse_hits, n, dedupe=True):
    dense_ranks = {row["_id"]: i for i, row in enumerate(dense_hits)}
    sparse_ranks = {row["_id"]: i for i, row in enumerate(sparse_hits)}
    document_ids = {row["_id"]: row["document_id"] for row in dense_hits}
    document_ids.update({row["_id"]: row["document_id"] for row in sparse_hits})
    # A hit found by only one retriever still counts. Give the missing side the
    # worst observed rank instead of dropping the hit, otherwise a relevant
    # chunk outside the other retriever's top-N silently disappears.
    worst_rank = max(len(dense_hits), len(sparse_hits))
    ranked = []
    for record_id in set(dense_ranks) | set(sparse_ranks):
        score = -(
            0.7 / (60 + dense_ranks.get(record_id, worst_rank))
            + 0.3 / (60 + sparse_ranks.get(record_id, worst_rank))
        )
        ranked.append((score, record_id, document_ids[record_id]))
    ordered = sorted(ranked)
    if not dedupe:
        return [(record_id, score) for score, record_id, _ in ordered[:n]]

    selected = []
    seen = set()
    for score, record_id, doc_id in ordered:
        if doc_id not in seen:
            selected.append((record_id, score))
            seen.add(doc_id)
    return selected[:n]


def ranked_chunks(index, namespace, dense, sparse, n, document_id):
    where = {"document_id": {"$eq": document_id}} if document_id else None
    with ThreadPoolExecutor(max_workers=1) as worker:
        dense_request = worker.submit(index.search, namespace, "embedding", dense, 200, where, ["document_id"])
        sparse_hits = index.search(namespace, "sparse_embedding", sparse, 200, where, ["document_id"])
        dense_hits = dense_request.result()
    # A document-scoped search already has one document, so per-document
    # grouping would collapse every result to a single chunk.
    ranked = grouped_ranks(dense_hits, sparse_hits, n, dedupe=not document_id)
    if not ranked:
        return []
    docs = index.fetch(namespace, [rid for rid, _ in ranked], ["text", "document_id"])
    if document_id and any(docs[rid]["document_id"] != document_id for rid, _ in ranked):
        raise RuntimeError("Retrieved chunk outside requested document")
    return [{"id": rid, "score": score, "text": docs[rid]["text"]} for rid, score in ranked]


def tenant_namespace(collection, tenant_id):
    return f"{NAMESPACE_PREFIX}{collection}_{tenant_id or 'default'}"


def store_document_chunks(chunks, file_name, document_id=None, tenant_id=None):
    try:
        index = get_index()
        namespace = tenant_namespace("documents", tenant_id)
        source_id = document_id or file_name
        for start in range(0, len(chunks), 32):
            part = chunks[start:start + 32]
            # "v2" keeps new ids apart from older, larger chunks, which the
            # existence check below would otherwise keep in place.
            ids = [f"{source_id}-v2-{c['index']}" for c in part]
            try:
                existing = index.fetch(namespace, ids, ["document_id"])
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 404:
                    raise
                # A tenant's namespace appears on its first successful upsert.
                existing = {}
            pending = [(rid, c) for rid, c in zip(ids, part, strict=True) if rid not in existing]
            if not pending:
                continue
            vectors = _embed([c["text"] for _, c in pending])
            docs = (make_document(rid, c["text"], {"document_id": source_id, "source": file_name,
                                                   "chunk_index": c["index"], "page": c["page"]},
                                  dense, sparse)
                    for (rid, c), (dense, sparse) in zip(pending, vectors, strict=True))
            for batch in batches(docs):
                index.upsert(namespace, batch)
        return True
    except Exception as error:
        logger.error("Pinecone chunk write failed ({})", type(error).__name__)
        return False


def search_document_chunks(question, tenant_id=None, n=5, document_id=None):
    try:
        dense, sparse = _embed([question], "query")[0]
        rows = ranked_chunks(get_index(), tenant_namespace("documents", tenant_id),
                             dense, sparse, n, document_id)
        return [row["text"] for row in rows]
    except Exception as error:
        logger.error("Pinecone search failed ({})", type(error).__name__)
        raise VectorSearchError("Document search is temporarily unavailable") from error


def get_semantic_question_cache(question, document_id, tenant_id=None, threshold=0.3):
    try:
        if OPENROUTER_EMBEDDING_MODEL != DENSE_MODEL:
            raise ValueError("Configured dense model differs from the verified index")
        dense = embed_texts([question], model=DENSE_MODEL)[0]
        cutoff = int(time.time()) - SEMANTIC_CACHE_TTL_SECONDS
        hits = get_index().search(
            tenant_namespace("semantic_cache", tenant_id),
            "embedding",
            dense,
            1,
            {"$and": [
                {"document_id": {"$eq": document_id}},
                {"created_at": {"$gte": cutoff}},
            ]},
            ["document_id", "source", "question", "text", "created_at"],
        )
        if not hits or hits[0]["_score"] <= 1 - threshold:
            return None
        hit = hits[0]
        created_at = hit.get("created_at")
        if created_at is not None and time.time() - created_at > SEMANTIC_CACHE_TTL_SECONDS:
            return None
        return {"answer": hit["text"], "metadata": {"source": hit["source"], "question": hit["question"]}}
    except Exception as error:
        logger.error("Pinecone semantic lookup failed ({})", type(error).__name__)
        return None


def save_semantic_question_cache(question, answer, file_name, document_id, tenant_id=None):
    try:
        cache_id = hashlib.sha256(f"{question}{document_id}{tenant_id or ''}".encode()).hexdigest()
        # Match questions against questions. The answer stays in ``text`` (what
        # the cache returns); the vector is built from the question that
        # produced it, so a paraphrase can find it later.
        dense, sparse = _embed([question])[0]
        doc = make_document(
            cache_id,
            answer,
            {
                "question": question,
                "source": file_name,
                "document_id": document_id,
                "created_at": int(time.time()),
            },
            dense,
            sparse,
        )
        index = get_index()
        namespace = tenant_namespace("semantic_cache", tenant_id)
        cutoff = int(time.time()) - SEMANTIC_CACHE_TTL_SECONDS
        # Pinecone has no native TTL, so drop this document's expired entries
        # as new ones are written. Best effort: a failed purge must not block
        # caching the new answer.
        try:
            index.delete(namespace, filter={
                "$and": [
                    {"document_id": {"$eq": document_id}},
                    {"created_at": {"$lt": cutoff}},
                ]
            })
        except Exception as error:
            logger.warning("Pinecone semantic purge failed ({})", type(error).__name__)
        index.upsert(namespace, [doc])
    except Exception as error:
        logger.error("Pinecone semantic write failed ({})", type(error).__name__)
