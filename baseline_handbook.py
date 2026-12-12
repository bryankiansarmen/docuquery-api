"""Run from the API checkout with its existing dependencies and environment."""

import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from statistics import median
from time import perf_counter

import chromadb
from chromadb import K, Knn, Rrf, Search
from chromadb.execution.expression.operator import GroupBy, MinK
from chromadb.utils.embedding_functions import ChromaCloudSpladeEmbeddingFunction
from dotenv import load_dotenv

FILENAME = "employee_handbook_rag_test.pdf"
QUESTION = "how many leaves employee have"
REFERENCE = "Full-time employees receive 15 days of annual leave per calendar year."


@contextmanager
def capture_stage(name):
    try:
        yield
    except Exception as error:
        # SDK wrappers can put response bodies in their messages. Only report types and status.
        details = []
        cause = error
        seen = set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            detail = type(cause).__name__
            status = getattr(cause, "status_code", None)
            if status is None:
                status = getattr(getattr(cause, "response", None), "status_code", None)
            if isinstance(status, int) and 100 <= status <= 599:
                detail += f" HTTP {status}"
            details.append(detail)
            cause = cause.__cause__ or cause.__context__
        raise SystemExit(f"Baseline failed during {name} ({' -> '.join(details)}).") from None


def find_document(client, tenant, document_id):
    matches = {}
    offset = 0
    while True:
        page = client.list_collections(limit=100, offset=offset)
        if not page:
            break
        for collection in page:
            if not collection.name.startswith("documents_"):
                continue
            if tenant is not None and collection.name != f"documents_{tenant}":
                continue
            position = 0
            while True:
                records = collection.get(where={"source": FILENAME}, include=["metadatas"],
                                         limit=100, offset=position)
                if not records["ids"]:
                    break
                for meta in records["metadatas"]:
                    candidate = meta["document_id"]
                    if document_id is None or candidate == document_id:
                        matches[(collection.name, candidate)] = collection
                position += len(records["ids"])
        offset += len(page)
    if len(matches) != 1:
        raise SystemExit(f"Found {len(matches)} matching documents. Check filename, "
                         "or pass --tenant and --document-id to select one.")
    (_, selected_id), collection = matches.popitem()
    return collection, selected_id


def summarize(rows, document_id):
    if len(rows) > 1:
        raise ValueError("Grouped single-document query returned multiple chunks")
    results = []
    for row in rows:
        meta = row["metadata"]
        if meta["document_id"] != document_id or meta["source"] != FILENAME:
            raise ValueError("Retrieved passage is outside the requested document")
        passage = row["document"]
        normalized = " ".join(passage.split()).casefold()
        reference = REFERENCE.casefold()
        pos = normalized.find(reference)
        start = max(0, pos - 100) if pos >= 0 else 0
        results.append({"id": row["id"], "score": row["score"],
                        "chunk_index": meta["chunk_index"],
                        "passage_sha256": hashlib.sha256(passage.encode()).hexdigest(),
                        "reference_sentence_present": pos >= 0,
                        "normalized_excerpt": normalized[start:start + 400]})
    return results


def write_report(report):
    summary = {key: report[key] for key in (
        "question", "filename", "metric", "stored_dimension", "first_results",
        "first_request", "warm_latency",
    ) if key in report}
    if sys.stdout.isatty():
        print(json.dumps(summary, indent=2))
    else:
        # Redirection preserves the full replay data and leaves the summary on the console.
        print(json.dumps(report, indent=2))
        print(json.dumps(summary, indent=2), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant")
    parser.add_argument("--document-id")
    parser.add_argument("--smoke", action="store_true", help="Run the query once")
    args = parser.parse_args()
    load_dotenv(".env")
    from app.clients.openrouter import embed_texts

    client = chromadb.CloudClient(tenant=os.getenv("CHROMA_TENANT"),
                                  database=os.getenv("CHROMA_DATABASE", "docuquery"),
                                  cloud_host=os.getenv("CHROMA_HOST", "api.trychroma.com"),
                                  cloud_port=int(os.getenv("CHROMA_PORT", "443")),
                                  api_key=os.environ["CHROMA_API_KEY"])
    collection, document_id = find_document(client, args.tenant, args.document_id)
    model = collection.get_model()
    keys = model.serialized_schema["keys"]
    dense = keys["#embedding"]["float_list"]["vector_index"]["config"]
    sparse = keys["sparse_embedding"]["sparse_vector"]["sparse_vector_index"]["config"]
    dense_ef = dense["embedding_function"]
    sparse_ef = sparse["embedding_function"]
    if dense_ef["name"] != "openrouter_bge_m3" or sparse_ef["name"] != "chroma-cloud-splade":
        raise SystemExit("Stored encoders differ from the reviewed application schema.")
    dense_model = dense_ef["config"]["model_name"]
    encoder = ChromaCloudSpladeEmbeddingFunction.build_from_config(sparse_ef["config"])
    sample = collection.get(where={"document_id": document_id}, limit=1, include=["embeddings"])
    stored_dimension = len(sample["embeddings"][0])
    report = {"question": QUESTION, "filename": FILENAME, "reference_answer": REFERENCE,
              "document_id": document_id, "collection_id": str(collection.id),
              "metric": dense.get("space"), "dense_model": dense_model,
              "stored_dimension": stored_dimension, "sparse_model": sparse_ef["config"]["model"]}
    print(f"Handbook located. Stored dimension={stored_dimension}, metric={dense.get('space')}.",
          file=sys.stderr)
    elapsed = []
    observations = []
    for i in range(1 if args.smoke else 34):
        start = perf_counter()
        with capture_stage("OpenRouter dense embedding"):
            dense_query = embed_texts([QUESTION], model=dense_model)[0]
        if len(dense_query) != stored_dimension:
            raise SystemExit(f"Query dimension {len(dense_query)} differs from stored dimension {stored_dimension}.")
        with capture_stage("Chroma Cloud SPLADE query embedding"):
            sparse_query = encoder.embed_query([QUESTION])[0]
        rank = Rrf(ranks=[Knn(query=dense_query, key=K.EMBEDDING, return_rank=True, limit=200),
                          Knn(query=sparse_query, key="sparse_embedding", return_rank=True, limit=200)],
                   weights=[0.7, 0.3], k=60)
        query = (Search().where(K("document_id") == document_id).rank(rank)
                 .group_by(GroupBy(keys=K("document_id"), aggregate=MinK(keys=K.SCORE, k=1)))
                 .limit(5).select(K.DOCUMENT, K.SCORE, "source", "document_id", "chunk_index"))
        before_search = perf_counter()
        with capture_stage("Chroma hybrid search"):
            rows = collection.search(query).rows()[0]
        end = perf_counter()
        times = {"text_retrieval_ms": round(1000 * (end - start), 3),
                 "vector_search_ms": round(1000 * (end - before_search), 3)}
        observed = summarize(rows, document_id)
        if i == 0:
            report.update(first_request=times, first_results=observed)
            # Keep the exact query inputs for the later database-only comparison.
            report["query_vectors"] = {"dense": dense_query, "sparse": sparse_query.to_dict()}
            for field, vector in [(K.EMBEDDING, dense_query), ("sparse_embedding", sparse_query)]:
                candidates = (Search().where(K("document_id") == document_id)
                              .rank(Knn(query=vector, key=field, limit=200))
                              .limit(200).select(K.SCORE))
                label = "dense_candidates" if field is K.EMBEDDING else "sparse_candidates"
                with capture_stage(f"Chroma {label} search"):
                    report[label] = collection.search(candidates).rows()[0]
        if i >= 4:
            elapsed.append(times)
            observations.append([(hit["id"], hit["score"], hit["passage_sha256"]) for hit in observed])
    if elapsed:
        report["warm_samples"] = elapsed
        report["warm_ranked_hits"] = observations
        report["warm_latency"] = {}
        for key in elapsed[0]:
            values = sorted(sample[key] for sample in elapsed)
            report["warm_latency"][key] = {"p50": median(values),
                                            "p95": values[math.ceil(0.95 * len(values)) - 1]}
    write_report(report)


if __name__ == "__main__":
    with capture_stage("baseline setup or result processing"):
        main()
