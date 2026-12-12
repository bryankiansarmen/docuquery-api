"""Read-only Chroma snapshot, resumable Pinecone copy and parity checks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import sys
import time
from functools import lru_cache
from uuid import uuid4
from statistics import median

import chromadb
from chromadb import K, Knn, Rrf, Search
from chromadb.execution.expression.operator import GroupBy, MinK
from dotenv import load_dotenv

from app.db.pinecone import (API_VERSION, DENSE_MODEL, DIMENSION, SPARSE_MODEL,
                             batches, encode, get_index, identifier, make_document)


class MigrationError(Exception):
    """Messages intentionally omit credentials, document text and vector data."""


def inventory(client):
    entries = {}
    offset = 0
    while page := client.list_collections(limit=100, offset=offset):
        for col in page:
            name = identifier(col.name)
            if not name.startswith(("documents_", "semantic_cache_")) or name in entries:
                raise MigrationError("Unexpected or repeated source collection")
            model = col.get_model()
            keys = (model.serialized_schema or {}).get("keys", {})
            try:
                dense = keys["#embedding"]["float_list"]["vector_index"]["config"]
                sparse = keys["sparse_embedding"]["sparse_vector"]["sparse_vector_index"]["config"]
                d, s = dense["embedding_function"], sparse["embedding_function"]
                compatible = (dense["space"] == "cosine" and d["name"] == "openrouter_bge_m3"
                              and d["config"]["model_name"] == DENSE_MODEL
                              and s["name"] == "chroma-cloud-splade" and s["config"]["model"] == SPARSE_MODEL)
            except (KeyError, TypeError):
                compatible = False
            count = col.count()
            if not compatible or (count and model.dimension not in (None, DIMENSION)):
                raise MigrationError(f"Unverified schema or dimension for {name}")
            entries[name] = {"id": str(col.id), "count": count, "version": model.version,
                             "log_position": model.log_position,
                             "schema_hash": hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()}
        offset += len(page)
    if not entries:
        raise MigrationError("Source database contains no DocuQuery collections")
    return entries


def export_rows(col, expected):
    offset = 0
    while offset < expected:
        page = col.get(limit=50, offset=offset, include=["metadatas", "documents", "embeddings"])
        ids = page["ids"]
        if not ids:
            raise MigrationError("Source changed during pagination")
        missing = [rid for rid, meta in zip(ids, page["metadatas"], strict=True)
                   if "sparse_embedding" not in (meta or {})]
        projected = {}
        if missing:
            query = Search().where(K.ID.is_in(missing)).limit(len(missing)).select("sparse_embedding")
            try:
                projected = {r["id"]: r.get("metadata", {}).get("sparse_embedding")
                             for r in col.search(query).rows()[0]}
            except Exception as error:
                raise MigrationError(f"Sparse export projection failed in {col.name} at offset {offset} "
                                     f"({type(error).__name__}). No vectors were regenerated.") from error
        for rid, text, meta, vec in zip(ids, page["documents"], page["metadatas"], page["embeddings"], strict=True):
            fields = dict(meta or {})
            sparse = fields.pop("sparse_embedding", projected.get(rid))
            if sparse is None:
                raise MigrationError(f"Stored sparse vector unavailable in {col.name} at offset {offset}")
            if hasattr(sparse, "to_dict"):
                sparse = sparse.to_dict()
            if not isinstance(fields.get("source"), str):
                raise MigrationError("Missing source metadata")
            if col.name.startswith("documents_"):
                if not isinstance(fields.get("document_id"), str) or type(fields.get("chunk_index")) is not int:
                    raise MigrationError("Invalid chunk metadata")
            elif not isinstance(fields.get("question"), str):
                raise MigrationError("Invalid cache metadata")
            try:
                yield make_document(rid, text, fields, [float(x) for x in vec], sparse)
            except (ValueError, TypeError, KeyError) as exc:
                tag = hashlib.sha256(rid.encode()).hexdigest()[:12]
                raise MigrationError(f"Invalid payload in {col.name}, record fingerprint {tag} ({type(exc).__name__})") from exc
        offset += len(ids)


def source_client():
    # Never import app.db.chroma here: its normal app startup can create collections.
    return chromadb.CloudClient(tenant=os.getenv("CHROMA_TENANT"),
                                database=os.getenv("CHROMA_DATABASE", "docuquery"),
                                api_key=os.environ["CHROMA_API_KEY"],
                                cloud_host=os.getenv("CHROMA_HOST", "api.trychroma.com"),
                                cloud_port=int(os.getenv("CHROMA_PORT", "443")))


def dry_run(path):
    client = source_client()
    source = inventory(client)
    source_key = json.dumps([os.getenv("CHROMA_HOST", "api.trychroma.com"), os.getenv("CHROMA_TENANT"),
                             os.getenv("CHROMA_DATABASE", "docuquery"), source], sort_keys=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS docs (ns TEXT, id TEXT, payload BLOB NOT NULL, PRIMARY KEY(ns,id))")
    db.execute("CREATE TABLE IF NOT EXISTS completed (ns TEXT PRIMARY KEY, digest TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS copied (ns TEXT PRIMARY KEY, last_id TEXT NOT NULL)")
    with db:
        db.execute("INSERT OR IGNORE INTO state VALUES ('source', ?)", (source_key,))
        if db.execute("SELECT value FROM state WHERE key='source'").fetchone()[0] != source_key:
            raise MigrationError("Source changed. Use a new snapshot file.")
    for name, info in source.items():
        if db.execute("SELECT 1 FROM completed WHERE ns=?", (name,)).fetchone():
            continue
        col = client.get_collection(name, embedding_function=None)
        with db:
            for doc in export_rows(col, info["count"]):
                db.execute("INSERT INTO docs VALUES (?,?,?)", (name, doc["_id"], encode(doc)))
            count, digest = check_rows(db, name)
            if count != info["count"]:
                raise MigrationError("Snapshot count mismatch")
            db.execute("INSERT INTO completed VALUES (?,?)", (name, digest))
    if inventory(client) != source:
        raise MigrationError("Source changed during capture. Use a new snapshot under a write fence.")
    with db:
        db.execute("INSERT OR REPLACE INTO state VALUES ('ready','1')")
    result = summary(db)
    db.close()
    return result


def check_rows(db, ns):
    digest = hashlib.sha256()
    count = 0
    for rid, payload in db.execute("SELECT id,payload FROM docs WHERE ns=? ORDER BY id", (ns,)):
        digest.update(hashlib.sha256(rid.encode()).digest())
        digest.update(hashlib.sha256(payload).digest())
        count += 1
    return count, digest.hexdigest()


def summary(db):
    counts = {}
    for ns, digest in db.execute("SELECT ns,digest FROM completed"):
        count, actual = check_rows(db, ns)
        if digest != actual:
            raise MigrationError("Snapshot checksum mismatch")
        size = db.execute("SELECT COALESCE(SUM(length(payload)),0) FROM docs WHERE ns=?", (ns,)).fetchone()[0]
        rows = db.execute("SELECT payload FROM docs WHERE ns=? ORDER BY id", (ns,))
        batch_count = 0
        estimated_wu = 0
        max_nonzeros = 0
        for batch in batches(json.loads(row[0]) for row in rows):
            batch_count += 1
            estimated_wu += max(5, (len(encode({"documents": batch})) + 999) // 1000)
            max_nonzeros = max(max_nonzeros, max(len(d["sparse_embedding"]["indices"]) for d in batch))
        counts[ns] = {"records": count, "serialized_bytes": size, "batches": batch_count,
                      "estimated_write_units": estimated_wu, "maximum_sparse_nonzeros": max_nonzeros,
                      "digest": digest}
    return counts


def destination(db, index, *, allow_start):
    name = os.environ["PINECONE_INDEX_NAME"]
    import httpx
    from urllib.parse import quote
    r = httpx.get(f"https://api.pinecone.io/indexes/{quote(name, safe='')}",
                  headers={"Api-Key": os.environ["PINECONE_API_KEY"], "X-Pinecone-Api-Version": API_VERSION},
                  timeout=20)
    r.raise_for_status()
    info = r.json()
    fields = info["schema"]["fields"]
    if (info["host"] != index.host or not info["status"]["ready"]
            or fields.get("embedding", {}).get("dimension") != DIMENSION
            or fields["embedding"].get("metric") != "cosine"
            or fields["embedding"].get("type") != "dense_vector"
            or fields.get("sparse_embedding", {}).get("type") != "sparse_vector"
            or set(fields) != {"embedding", "sparse_embedding"}):
        raise MigrationError("Destination host, readiness or schema mismatch")
    host = db.execute("SELECT value FROM state WHERE key='destination'").fetchone()
    if host:
        if host[0] != index.host:
            raise MigrationError("Snapshot is bound to another destination")
    elif allow_start:
        stats = index.request("/describe_index_stats", {})
        if stats["totalVectorCount"] or any(v.get("vectorCount") for v in stats["namespaces"].values()):
            raise MigrationError("Initial destination must be an empty dedicated index")
        with db:
            db.execute("INSERT INTO state VALUES ('destination',?)", (index.host,))
    else:
        raise MigrationError("No prior copy to this destination")


def copy(db, index, counts):
    for ns in counts:
        checkpoint = db.execute("SELECT last_id FROM copied WHERE ns=?", (ns,)).fetchone()
        cursor = db.execute("SELECT payload FROM docs WHERE ns=? AND id>? ORDER BY id",
                            (ns, checkpoint[0] if checkpoint else ""))
        for batch in batches(json.loads(row[0]) for row in cursor):
            index.upsert(ns, batch)
            with db:
                db.execute("INSERT OR REPLACE INTO copied VALUES (?,?)", (ns, batch[-1]["_id"]))
                if ns in index.last_write_lsn:
                    db.execute("INSERT OR REPLACE INTO state VALUES (?,?)",
                               ("lsn:" + ns, str(index.last_write_lsn[ns])))


def same_record(source, target):
    # Pinecone returns float32 vector values; keep metadata and text comparisons lossless.
    if set(source) != set(target):
        return False
    for key in source:
        a, b = source[key], target[key]
        if key == "embedding":
            if len(a) != len(b) or struct.pack(f"<{len(a)}f", *a) != struct.pack(f"<{len(b)}f", *b):
                return False
        elif key == "sparse_embedding":
            if a["indices"] != b["indices"] or not same_record({"embedding": a["values"]}, {"embedding": b["values"]}):
                return False
        elif isinstance(a, bool) != isinstance(b, bool) or a != b:
            return False
    return True


def verify_records(db, index, counts):
    stats = index.request("/describe_index_stats", {})
    actual = {ns: meta["vectorCount"] for ns, meta in stats["namespaces"].items() if meta["vectorCount"]}
    for key, family in [("regeneration_id", "splade"), ("hosted_sparse_v0_id", "pc_sparse_v0")]:
        run = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        if run:
            for ns in counts:
                comparison = f"{family}_{run[0]}_{ns}"
                if comparison not in counts:
                    actual.pop(comparison, None)
    if actual != {ns: value["records"] for ns, value in counts.items() if value["records"]}:
        return False
    for ns in counts:
        sentinel = db.execute("SELECT payload FROM docs WHERE ns=? ORDER BY id DESC LIMIT 1", (ns,)).fetchone()
        if sentinel:
            doc = json.loads(sentinel[0])
            where = ({"$and": [{"document_id": {"$eq": doc["document_id"]}},
                               {"chunk_index": {"$eq": doc["chunk_index"]}}]}
                     if "document_id" in doc else {"source": {"$eq": doc["source"]}})
            hits = index.search(ns, "embedding", doc["embedding"], 1, where, ["source"])
            if not hits or hits[0]["source"] != doc["source"]:
                return False
            write_lsn = db.execute("SELECT value FROM state WHERE key=?", ("lsn:" + ns,)).fetchone()
            if write_lsn and ns in index.last_search_lsn and index.last_search_lsn[ns] < int(write_lsn[0]):
                return False
        page = db.execute("SELECT payload FROM docs WHERE ns=? ORDER BY id", (ns,))
        while rows := page.fetchmany(32):
            docs = [json.loads(row[0]) for row in rows]
            found = index.fetch(ns, [doc["_id"] for doc in docs])
            if any(not same_record(doc, found.get(doc["_id"], {})) for doc in docs):
                return False
    return True


@lru_cache(maxsize=1)
def legacy_encoder():
    try:
        from fastembed import SparseTextEmbedding
    except ImportError as exc:
        raise MigrationError("Legacy encoder verification needs fastembed==0.9.1 on the migration machine") from exc
    return SparseTextEmbedding(model_name=SPARSE_MODEL)


def sparse_vectors(texts):
    return [{"indices": row.indices.tolist(), "values": row.values.tolist()}
            for row in legacy_encoder().embed(texts, batch_size=1)]


def verify_sparse_encoder(db, baseline):

    def check(sample, text, expected):
        actual, = sparse_vectors([text])
        old = dict(zip(expected["indices"], expected["values"], strict=True))
        new = dict(zip(actual["indices"], actual["values"], strict=True))
        shared = old.keys() & new.keys()
        drift = [abs(old[i] - new[i]) for i in shared
                 if not math.isclose(old[i], new[i], rel_tol=1e-4, abs_tol=1e-6)]
        if actual["indices"] == expected["indices"] and not drift:
            return True
        print(json.dumps({"sparse_mismatch": sample, "shared_ids": len(shared),
                          "missing_ids": len(old.keys() - new.keys()), "extra_ids": len(new.keys() - old.keys()),
                          "weights_outside_tolerance": len(drift), "max_weight_error": max(drift, default=0)}))
        return False

    passed = check("baseline_query", baseline["question"], baseline["query_vectors"]["sparse"])
    for number, (payload,) in enumerate(db.execute("SELECT payload FROM docs ORDER BY ns,id"), 1):
        doc = json.loads(payload)
        if not check(f"record_{number}", doc["text"], doc["sparse_embedding"]):
            passed = False
    if not passed:
        raise MigrationError("Local SPLADE differs from the captured Chroma vector; keep source active")


def verify_baseline(db, index, baseline, prefix=""):
    from app.services.pinecone_vector import _embed, ranked_chunks
    source = json.loads(db.execute("SELECT value FROM state WHERE key='source'").fetchone()[0])[-1]
    ns = next((name for name, info in source.items() if info["id"] == baseline["collection_id"]), None)
    if ns is None:
        raise MigrationError("Baseline collection UUID is absent from snapshot")
    vectors = baseline["query_vectors"]

    def search(doc_id):
        return ranked_chunks(index, prefix + ns, vectors["dense"], vectors["sparse"], 5, doc_id)

    missing = "__docuquery_missing__"
    while db.execute("SELECT 1 FROM docs WHERE ns=? AND json_extract(CAST(payload AS TEXT),'$.document_id')=?",
                     (ns, missing)).fetchone():
        missing += "_"
    if search(missing):
        raise MigrationError("Negative document filter returned a match")
    expected = [r["id"] for r in baseline["first_results"]]
    source_hashes = {r["id"]: r["passage_sha256"] for r in baseline["first_results"]}
    times, text_times, differences = [], [], []
    for i in range(34):
        start = time.perf_counter()
        rows = search(baseline["document_id"])
        duration = (time.perf_counter() - start) * 1000
        ids = [r["id"] for r in rows]
        if ids != expected or any(hashlib.sha256(r["text"].encode()).hexdigest() != source_hashes.get(r["id"]) for r in rows):
            differences.append({"request": i, "result_ids": ids,
                                "overlap": len(set(ids) & set(expected)) / max(1, len(ids), len(expected))})
        if i >= 4:
            times.append(duration)
    for i in range(34):
        start = time.perf_counter()
        if prefix.startswith("pc_sparse_v0_"):
            dense, sparse = _embed([baseline["question"]], "query")[0]
        else:
            from app.clients.openrouter import embed_texts
            dense, = embed_texts([baseline["question"]], model=DENSE_MODEL)
            sparse, = sparse_vectors([baseline["question"]])
        rows = ranked_chunks(index, prefix + ns, dense, sparse, 5, baseline["document_id"])
        duration = (time.perf_counter() - start) * 1000
        if [r["id"] for r in rows] != expected:
            differences.append({"text_request": i, "result_ids": [r["id"] for r in rows]})
        if i >= 4:
            text_times.append(duration)
    p95 = sorted(times)[28]
    chroma = baseline["warm_latency"]["vector_search_ms"]
    print(json.dumps({"chroma_vector_search_ms": chroma, "pinecone_vector_search_ms":
                      {"p50": median(times), "p95": p95}, "expected_ids": expected,
                      "chroma_text_retrieval_ms": baseline["warm_latency"]["text_retrieval_ms"],
                      "pinecone_text_retrieval_ms": {"p50": median(text_times), "p95": sorted(text_times)[28]},
                      "ranking_differences": differences, "negative_filter": "passed"}))
    if (differences or p95 > chroma["p95"] * 1.2
            or sorted(text_times)[28] > 1.2 * baseline["warm_latency"]["text_retrieval_ms"]["p95"]):
        raise MigrationError("Retrieval or latency gate failed; keep source active")
    if prefix:
        from app.clients.openrouter import get_chat_client
        from app.services.llm import generate_answer
        answer = generate_answer(baseline["question"], [row["text"] for row in rows], [], get_chat_client())
        print(json.dumps({"generated_answer": answer, "reference_answer": baseline["reference_answer"],
                          "retrieved_source": baseline["filename"], "supporting_chunks": expected}))


def compare_filters(db, index, baseline, prefix="", local_sparse=None):
    from chromadb.api.types import SparseVector
    from app.services.pinecone_vector import ranked_chunks
    source = source_client()
    manifest = json.loads(db.execute("SELECT value FROM state WHERE key='source'").fetchone()[0])[-1]
    if inventory(source) != manifest:
        raise MigrationError("Source changed since snapshot; live filter comparison is inconclusive")
    dense = baseline["query_vectors"]["dense"]
    sparse = baseline["query_vectors"]["sparse"]
    rank = Rrf(ranks=[Knn(query=dense, key=K.EMBEDDING, return_rank=True, limit=200),
                      Knn(query=SparseVector.from_dict(sparse), key="sparse_embedding",
                          return_rank=True, limit=200)], weights=[0.7, 0.3], k=60)
    failed = False
    for ns, info in manifest.items():
        if not info["count"]:
            continue
        col = source.get_collection(ns, embedding_function=None)
        sample = json.loads(db.execute("SELECT payload FROM docs WHERE ns=? ORDER BY id LIMIT 1",
                                       (ns,)).fetchone()[0])
        if ns.startswith("documents_"):
            for scope in dict.fromkeys([None, sample["document_id"], baseline["document_id"]]):
                query = (Search().rank(rank).group_by(GroupBy(keys=K("document_id"),
                         aggregate=MinK(keys=K.SCORE, k=1))).limit(5).select(K.SCORE))
                if scope:
                    query = query.where(K("document_id") == scope)
                a = [r["id"] for r in col.search(query).rows()[0]]
                b = [r["id"] for r in ranked_chunks(index, prefix + ns, dense, local_sparse or sparse, 5, scope)]
                print(json.dumps({"namespace": ns, "document_filter": scope, "chroma_ids": a,
                                  "pinecone_ids": b, "overlap": len(set(a) & set(b)) / max(len(a), len(b))
                                  if a or b else None}))
                failed |= a != b
        else:
            for filename in dict.fromkeys([sample["source"], baseline["filename"], "__docuquery_missing__"]):
                query = (Search().where(K("source") == filename).rank(Knn(query=dense, key=K.EMBEDDING))
                         .limit(1).select(K.SCORE))
                a = col.search(query).rows()[0]
                b = index.search(prefix + ns, "embedding", dense, 1, {"source": {"$eq": filename}}, ["source"])
                left = a[0]["id"] if a else None
                right = b[0]["_id"] if b else None
                hit_a = bool(a and a[0]["score"] < 0.3)
                hit_b = bool(b and b[0]["_score"] > 0.7)
                print(json.dumps({"namespace": ns, "chroma_id": left, "pinecone_id": right,
                                  "chroma_cache_hit": hit_a, "pinecone_cache_hit": hit_b}))
                failed |= left != right or hit_a != hit_b
    if failed:
        raise MigrationError("Filter, top-k or semantic-cache parity failed")


def check_previous_pilot(db, index, counts):
    prior = db.execute("SELECT value FROM state WHERE key='regeneration_id'").fetchone()
    if not prior:
        return
    prefix = f"splade_{prior[0]}_"
    stats = index.request("/describe_index_stats", {})["namespaces"]
    live = {ns[len(prefix):]: meta["vectorCount"] for ns, meta in stats.items()
            if ns.startswith(prefix) and meta["vectorCount"]}
    if live != {ns: info["records"] for ns, info in counts.items() if info["records"]}:
        raise MigrationError("Prior Pinecone namespaces changed; reconcile live writes before cutover")
    for ns in live:
        docs = [json.loads(row[0]) for row in db.execute("SELECT payload FROM docs WHERE ns=?", (ns,))]
        found = index.fetch(prefix + ns, [doc["_id"] for doc in docs])
        for doc in docs:
            actual = dict(found.get(doc["_id"], {}))
            actual.pop("sparse_embedding", None)
            del doc["sparse_embedding"]
            if not same_record(doc, actual):
                raise MigrationError("Prior Pinecone namespace contents differ from snapshot; reconcile live writes")


def regenerate_sparse(db, index, counts, manifest, baseline, *, hosted=False):
    if sum(item["records"] for item in counts.values()) != 7:
        raise MigrationError("Regeneration approved for the seven-record snapshot only")
    if hosted:
        check_previous_pilot(db, index, counts)
    if inventory(source_client()) != manifest or baseline["collection_id"] not in {
        info["id"] for info in manifest.values()
    }:
        raise MigrationError("Source or baseline differs from the approved snapshot")
    # Persist a random namespace allocation before the first write so retries use the same IDs.
    state_key = "hosted_sparse_v0_id" if hosted else "regeneration_id"
    with db:
        db.execute("INSERT OR IGNORE INTO state VALUES (?,?)", (state_key, uuid4().hex))
    run_id = db.execute("SELECT value FROM state WHERE key=?", (state_key,)).fetchone()[0]
    if len(run_id) != 32 or any(ch not in "0123456789abcdef" for ch in run_id):
        raise MigrationError("Invalid namespace allocation")
    prefix = f"pc_sparse_v0_{run_id}_" if hosted else f"splade_{run_id}_"
    print(json.dumps({"comparison_namespace_prefix": prefix}))
    query_sparse, = (index.embed_sparse([baseline["question"]], "query") if hosted
                     else sparse_vectors([baseline["question"]]))
    # The approved snapshot is small enough to stage and validate every replacement before writing.
    with sqlite3.connect(":memory:") as staged:
        db.backup(staged)
        targets = {}
        for ns, info in counts.items():
            target = identifier(prefix + ns)
            targets[target] = info
            for rid, payload in db.execute("SELECT id,payload FROM docs WHERE ns=? ORDER BY id", (ns,)):
                doc = json.loads(payload)
                sparse, = (index.embed_sparse([doc["text"]], "passage") if hosted else sparse_vectors([doc["text"]]))
                metadata = {k: v for k, v in doc.items() if k not in {"_id", "text", "embedding", "sparse_embedding"}}
                new = make_document(rid, doc["text"], metadata, doc["embedding"], sparse)
                staged.execute("INSERT INTO docs VALUES (?,?,?)", (target, rid, encode(new)))
        copy(staged, index, targets)
        deadline = time.monotonic() + 180
        while not verify_records(staged, index, counts | targets):
            if time.monotonic() >= deadline:
                raise MigrationError("Original or regenerated record comparison failed or visibility timed out")
            time.sleep(3)
        with db:
            for ns in targets:
                checkpoint = staged.execute("SELECT last_id FROM copied WHERE ns=?", (ns,)).fetchone()
                if checkpoint:
                    db.execute("INSERT OR REPLACE INTO copied VALUES (?,?)", (ns, checkpoint[0]))
                    if ns in index.last_write_lsn:
                        db.execute("INSERT OR REPLACE INTO state VALUES (?,?)",
                                   ("lsn:" + ns, str(index.last_write_lsn[ns])))
    print(json.dumps({"verified_regenerated_records": {ns: info["records"] for ns, info in targets.items()}}))
    compare_filters(db, index, baseline, prefix, query_sparse)
    local_baseline = {**baseline, "query_vectors": {**baseline["query_vectors"], "sparse": query_sparse}}
    verify_baseline(db, index, local_baseline, prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("dry-run", "copy", "verify", "verify-encoder", "regenerate-sparse", "regenerate-hosted"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    load_dotenv(Path(__file__).with_name(".env"))
    if args.snapshot.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise MigrationError("Store the private snapshot outside the API repository")
    if args.dry_run:
        print(json.dumps(dry_run(args.snapshot), indent=2))
        return
    if not args.snapshot.is_file() or (not args.copy and not args.baseline):
        parser.error("Existing snapshot required, plus --baseline for verification")
    with sqlite3.connect(args.snapshot) as db:
        if not db.execute("SELECT 1 FROM state WHERE key='ready' AND value='1'").fetchone():
            raise MigrationError("Incomplete snapshot")
        if args.verify_encoder:
            verify_sparse_encoder(db, json.loads(args.baseline.read_bytes()))
            print("Sparse encoder matches the captured query and all snapshot records.")
            return
        counts = summary(db)
        source = json.loads(db.execute("SELECT value FROM state WHERE key='source'").fetchone()[0])[-1]
        if {k: v["count"] for k, v in source.items()} != {k: v["records"] for k, v in counts.items()}:
            raise MigrationError("Snapshot manifest count mismatch")
        index = get_index()
        if args.copy and inventory(source_client()) != source:
            raise MigrationError("Source inventory differs from the frozen snapshot")
        destination(db, index, allow_start=args.copy)
        if args.regenerate_sparse or args.regenerate_hosted:
            regenerate_sparse(db, index, counts, source, json.loads(args.baseline.read_bytes()),
                              hosted=args.regenerate_hosted)
        elif args.copy:
            copy(db, index, counts)
            print("Copy acknowledged. Run --verify before enabling destination traffic.")
        else:
            deadline = time.monotonic() + 180
            while not verify_records(db, index, counts):
                if time.monotonic() >= deadline:
                    raise MigrationError("Visibility deadline exceeded or record/count mismatch")
                time.sleep(3)
            print(json.dumps({"verified_records": {ns: data["records"] for ns, data in counts.items()}}))
            baseline = json.loads(args.baseline.read_bytes())
            verify_sparse_encoder(db, baseline)
            compare_filters(db, index, baseline)
            verify_baseline(db, index, baseline)


if __name__ == "__main__":
    try:
        main()
    except MigrationError as error:
        sys.exit(str(error))
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        sys.exit(f"Migration stopped ({type(error).__name__}, HTTP status {status}).")
