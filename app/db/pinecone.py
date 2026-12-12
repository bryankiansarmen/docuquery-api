"""Pinecone Documents REST API, 2026-07. Uses an existing managed index."""
import json
import math
import os
import random
import re
import time
from functools import lru_cache
from urllib.parse import quote

import httpx

DIMENSION = 1024
DENSE_MODEL = "baai/bge-m3"
SPARSE_MODEL = "prithivida/Splade_PP_en_v1"
HOSTED_SPARSE_MODEL = "pinecone-sparse-english-v0"
API_VERSION = "2026-07"


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def identifier(value):
    if not isinstance(value, str) or not value or not value.isascii() or "\0" in value or len(value) > 512:
        raise ValueError("Invalid Pinecone record or namespace identifier")
    return value


def make_document(record_id, text, metadata, dense, sparse):
    identifier(record_id)
    if not isinstance(text, str) or metadata.keys() & {"_id", "embedding", "sparse_embedding", "text"}:
        raise ValueError("Invalid text or reserved metadata field")
    fields = {"text": text, **metadata}
    for key, value in fields.items():
        if not key or key.startswith(("_", "$")) or len(key.encode()) > 64:
            raise ValueError("Invalid Pinecone metadata field name")
        if isinstance(value, int) and abs(value) > 2**53:
            raise ValueError("Metadata integer exceeds exact float64 range")
        if not isinstance(value, (str, bool, float, int)) and not (
            isinstance(value, list) and all(isinstance(item, str) for item in value)
        ):
            raise ValueError("Unsupported metadata value type")
    if len(encode(fields)) > 40_000:
        raise ValueError("Record exceeds conservative 40 KB metadata budget")
    if len(dense) != DIMENSION or not all(math.isfinite(x) for x in dense):
        raise ValueError("Invalid dense embedding")
    indices, values = sparse["indices"], sparse["values"]
    if (not 0 < len(indices) == len(values) <= 2048 or indices != sorted(set(indices))
            or not all(type(i) is int and 0 <= i < 2**32 for i in indices)
            or not all(math.isfinite(x) for x in values)):
        raise ValueError("Invalid or oversized sparse embedding")
    if sparse.get("tokens") or sparse.get("labels"):
        raise ValueError("Sparse token labels require an explicit lossless mapping")
    return {"_id": record_id, **fields, "embedding": list(dense),
            "sparse_embedding": {"indices": indices, "values": values}}


def batches(records):
    batch, size = [], 20
    for doc in records:
        weight = len(encode(doc)) + 1
        if weight + 20 > 2_000_000:
            raise ValueError("Single document exceeds request limit")
        if batch and (len(batch) == 1000 or size + weight > 1_500_000):
            yield batch
            batch, size = [], 20
        batch.append(doc)
        size += weight
    if batch:
        yield batch


class DocumentIndex:
    def __init__(self):
        host = os.environ["PINECONE_INDEX_HOST"].removeprefix("https://").rstrip("/")
        if not re.fullmatch(r"[a-z0-9.-]+\.svc\.[a-z0-9.-]+\.pinecone\.io", host):
            raise ValueError("Expected a managed Pinecone index host")
        self.host = host
        self.last_write_lsn = {}
        self.last_search_lsn = {}
        self.http = httpx.Client(base_url=f"https://{host}", timeout=45,
                                 headers={"Api-Key": os.environ["PINECONE_API_KEY"],
                                          "X-Pinecone-Api-Version": API_VERSION,
                                          "Content-Type": "application/json"})

    def request(self, path, body, *, headers_out=None, headers=None):
        payload = encode(body)
        for attempt in range(4):
            try:
                response = self.http.post(path, content=payload, headers=headers)
            except httpx.TransportError:
                if attempt == 3:
                    raise
            else:
                if response.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                    response.raise_for_status()
                    if headers_out is not None:
                        headers_out.update(response.headers)
                    return response.json()
            time.sleep(2**attempt + random.random())

    def embed_sparse(self, texts, input_type):
        result = self.request("https://api.pinecone.io/embed", {
            "model": HOSTED_SPARSE_MODEL,
            "parameters": {"input_type": input_type, "truncate": "END", "max_tokens_per_sequence": 2048},
            "inputs": [{"text": text} for text in texts],
        }, headers={"X-Pinecone-Api-Version": "2025-10"})
        if result["model"] != HOSTED_SPARSE_MODEL or len(result["data"]) != len(texts):
            raise ValueError("Unexpected Pinecone inference response")
        vectors = []
        for row in result["data"]:
            pairs = sorted(zip(row["sparse_indices"], row["sparse_values"], strict=True))
            if not pairs or len(pairs) > 2048 or len({i for i, _ in pairs}) != len(pairs) or any(
                type(i) is not int or not 0 <= i < 2**32 or not math.isfinite(v) for i, v in pairs
            ):
                raise ValueError("Invalid Pinecone sparse vector")
            vectors.append({"indices": [i for i, _ in pairs], "values": [v for _, v in pairs]})
        return vectors

    def documents(self, namespace, operation, body, *, headers_out=None):
        ns = quote(identifier(namespace), safe="")
        return self.request(f"/namespaces/{ns}/documents/{operation}", body, headers_out=headers_out)

    def upsert(self, namespace, docs):
        headers = {}
        reply = self.documents(namespace, "upsert", {"documents": docs}, headers_out=headers)
        if reply["upserted_count"] != len(docs):
            raise RuntimeError("Incomplete upsert acknowledgement")
        if "x-pinecone-request-lsn" in headers:
            self.last_write_lsn[namespace] = int(headers["x-pinecone-request-lsn"])

    def search(self, namespace, field, vector, limit, where, fields):
        if field == "embedding":
            scoring = {"type": "dense_vector", "fields": [field], "values": vector}
        else:
            scoring = {"type": "sparse_vector", "fields": [field],
                       "sparse_values": {"indices": vector["indices"], "values": vector["values"]}}
        body = {"top_k": limit, "score_by": [scoring], "include_fields": fields}
        if where:
            body["filter"] = where
        headers = {}
        result = self.documents(namespace, "search", body, headers_out=headers)
        if "x-pinecone-max-indexed-lsn" in headers:
            self.last_search_lsn[namespace] = int(headers["x-pinecone-max-indexed-lsn"])
        return result["matches"]

    def fetch(self, namespace, ids, fields=None):
        body = {"ids": ids}
        if fields:
            body["include_fields"] = fields
        return self.documents(namespace, "fetch", body)["documents"]


@lru_cache(maxsize=1)
def get_index():
    return DocumentIndex()
