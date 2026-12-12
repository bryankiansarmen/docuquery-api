import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import httpx
from chromadb.utils.embedding_functions import ChromaCloudSpladeEmbeddingFunction
from loguru import logger

from app.clients.openrouter import OPENROUTER_EMBEDDING_MODEL, embed_texts
from app.db.pinecone import DENSE_MODEL, batches, get_index, make_document


@lru_cache(maxsize=1)
def _encoder():
    return ChromaCloudSpladeEmbeddingFunction()


def _embed(texts, *, query=False):
    if OPENROUTER_EMBEDDING_MODEL != DENSE_MODEL:
        raise ValueError("Configured dense model differs from the verified index")
    dense = embed_texts(texts, model=DENSE_MODEL)
    sparse = _encoder().embed_query(texts) if query else _encoder()(texts)
    if len(dense) != len(texts) or len(sparse) != len(texts):
        raise ValueError("Embedding response count mismatch")
    return list(zip(dense, [s.to_dict() for s in sparse], strict=True))


def grouped_ranks(dense_hits, sparse_hits, n):
    sparse_ranks = {row["_id"]: i for i, row in enumerate(sparse_hits)}
    ranked = []
    for i, hit in enumerate(dense_hits):
        if hit["_id"] in sparse_ranks:
            score = -(0.7 / (60 + i) + 0.3 / (60 + sparse_ranks[hit["_id"]]))
            ranked.append((score, hit["_id"], hit["document_id"]))
    selected = []
    seen = set()
    for score, record_id, doc_id in sorted(ranked):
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
    ranked = grouped_ranks(dense_hits, sparse_hits, n)
    if not ranked:
        return []
    docs = index.fetch(namespace, [rid for rid, _ in ranked], ["text", "document_id"])
    if document_id and any(docs[rid]["document_id"] != document_id for rid, _ in ranked):
        raise RuntimeError("Retrieved chunk outside requested document")
    return [{"id": rid, "score": score, "text": docs[rid]["text"]} for rid, score in ranked]


def store_document_chunks(chunks, file_name, document_id=None, tenant_id=None):
    try:
        index = get_index()
        namespace = f"documents_{tenant_id or 'default'}"
        source_id = document_id or file_name
        for start in range(0, len(chunks), 32):
            part = chunks[start:start + 32]
            ids = [f"{source_id}-{c['index']}" for c in part]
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
                                                   "chunk_index": c["index"]}, dense, sparse)
                    for (rid, c), (dense, sparse) in zip(pending, vectors, strict=True))
            for batch in batches(docs):
                index.upsert(namespace, batch)
        return True
    except Exception as error:
        logger.error("Pinecone chunk write failed ({})", type(error).__name__)
        return False


def search_document_chunks(question, tenant_id=None, n=5, document_id=None):
    try:
        dense, sparse = _embed([question], query=True)[0]
        rows = ranked_chunks(get_index(), f"documents_{tenant_id or 'default'}",
                             dense, sparse, n, document_id)
        return [row["text"] for row in rows]
    except Exception as error:
        logger.error("Pinecone search failed ({})", type(error).__name__)
        return []


def get_semantic_question_cache(question, file_name, tenant_id=None, threshold=0.3):
    try:
        if OPENROUTER_EMBEDDING_MODEL != DENSE_MODEL:
            raise ValueError("Configured dense model differs from the verified index")
        dense = embed_texts([question], model=DENSE_MODEL)[0]
        hits = get_index().search(f"semantic_cache_{tenant_id or 'default'}", "embedding", dense,
                                  1, {"source": {"$eq": file_name}}, ["source", "question", "text"])
        if hits and hits[0]["_score"] > 1 - threshold:
            hit = hits[0]
            return {"answer": hit["text"], "metadata": {"source": hit["source"], "question": hit["question"]}}
        return None
    except Exception as error:
        logger.error("Pinecone semantic lookup failed ({})", type(error).__name__)
        return None


def save_semantic_question_cache(question, answer, file_name, tenant_id=None):
    try:
        cache_id = hashlib.sha256(f"{question}{file_name}{tenant_id or ''}".encode()).hexdigest()
        dense, sparse = _embed([answer])[0]
        doc = make_document(cache_id, answer, {"question": question, "source": file_name}, dense, sparse)
        get_index().upsert(f"semantic_cache_{tenant_id or 'default'}", [doc])
    except Exception as error:
        logger.error("Pinecone semantic write failed ({})", type(error).__name__)
