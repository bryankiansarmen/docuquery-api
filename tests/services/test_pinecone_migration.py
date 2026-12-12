import json
import sqlite3
from threading import Barrier

import httpx
import pytest

from app.db.pinecone import DocumentIndex, make_document, encode
from app.services.pinecone_vector import grouped_ranks, ranked_chunks, get_semantic_question_cache
from migrate_vectors import copy, dry_run, same_record


def document(rid="chunk"):
    return make_document(rid, "leave policy", {"source": "handbook", "document_id": "d", "chunk_index": 0},
                         [0.125] * 1024, {"indices": [1, 7], "values": [0.3, 0.7]})


def test_rank_intersects_before_grouping_and_uses_zero_based_ranks():
    dense = [{"_id": rid, "document_id": doc} for rid, doc in [("a", "1"), ("b", "1"), ("c", "2"), ("d", "3")]]
    sparse = [dense[1], dense[0], dense[2]]
    result = grouped_ranks(dense, sparse, 5)
    assert [rid for rid, _ in result] == ["a", "c"]
    assert result[0][1] == pytest.approx(-0.0165847)


def test_document_round_trip_and_lossless_limits():
    doc = document()
    assert same_record(doc, json.loads(encode(doc)))
    assert not same_record(doc, {**doc, "chunk_index": False})
    with pytest.raises(ValueError):
        make_document("id", "x" * 41000, {}, doc["embedding"], doc["sparse_embedding"])
    with pytest.raises(ValueError):
        make_document("id", "", {"nested": {"x": 1}}, doc["embedding"], doc["sparse_embedding"])


def test_rest_search_and_fetch_use_the_same_tenant_and_document(monkeypatch):
    searches_started = Barrier(2, timeout=5)
    def reply(request):
        assert request.url.path.startswith("/namespaces/documents_org1/documents/")
        body = json.loads(request.content)
        if request.url.path.endswith("/search"):
            searches_started.wait()
            assert body["filter"] == {"document_id": {"$eq": "d"}}
            assert body["top_k"] == 200
            clause = body["score_by"][0]
            if clause["type"] == "sparse_vector":
                assert clause["sparse_values"] == {"indices": [1, 7], "values": [0.3, 0.7]}
            else:
                assert clause["values"] == [0.125] * 1024
            return httpx.Response(200, json={"matches": [{"_id": "chunk", "_score": 1, "document_id": "d"}]})
        assert body["ids"] == ["chunk"]
        return httpx.Response(200, json={"documents": {"chunk": document()}})

    monkeypatch.setenv("PINECONE_API_KEY", "fixture")
    monkeypatch.setenv("PINECONE_INDEX_HOST", "test.svc.use1.pinecone.io")
    index = DocumentIndex()
    index.http.close()
    with httpx.Client(base_url="https://test.svc.use1.pinecone.io", transport=httpx.MockTransport(reply)) as http:
        index.http = http
        doc = document()
        hits = ranked_chunks(index, "documents_org1", doc["embedding"], doc["sparse_embedding"], 5, "d")
    assert [r["text"] for r in hits] == ["leave policy"]


def test_cache_threshold_and_filename_filter(mocker):
    mocker.patch("app.services.pinecone_vector.embed_texts", return_value=[[0.5] * 1024])
    index = mocker.patch("app.services.pinecone_vector.get_index").return_value
    hit = {"_score": 0.7, "text": "answer", "question": "old", "source": "file"}
    index.search.return_value = [hit]
    assert get_semantic_question_cache("new", "file", "org") is None
    hit["_score"] = 0.71
    assert get_semantic_question_cache("new", "file", "org")["answer"] == "answer"
    assert index.search.call_args.args[0] == "semantic_cache_org"
    assert index.search.call_args.args[4] == {"source": {"$eq": "file"}}


def test_unacknowledged_batch_is_replayed_then_checkpointed(mocker):
    db = sqlite3.connect(":memory:")
    db.executescript("CREATE TABLE docs(ns,id,payload); CREATE TABLE copied(ns PRIMARY KEY,last_id);")
    db.execute("INSERT INTO docs VALUES (?,?,?)", ("documents_t", "chunk", encode(document())))
    db.commit()
    index = mocker.Mock(last_write_lsn={})
    index.upsert.side_effect = [TimeoutError(), None]
    with pytest.raises(TimeoutError):
        copy(db, index, {"documents_t": {}})
    assert db.execute("SELECT * FROM copied").fetchall() == []
    copy(db, index, {"documents_t": {}})
    copy(db, index, {"documents_t": {}})
    assert index.upsert.call_count == 2
    assert index.upsert.call_args_list[0] == index.upsert.call_args_list[1]
    db.close()


def test_dry_run_exports_stored_vectors_once_without_contacting_pinecone(tmp_path, mocker):
    doc = document()
    client = mocker.patch("migrate_vectors.source_client").return_value
    target = mocker.patch("migrate_vectors.get_index")
    mocker.patch("migrate_vectors.inventory", return_value={"documents_t": {"count": 1}})
    col = client.get_collection.return_value
    col.get.return_value = {"ids": ["chunk"], "documents": [doc["text"]], "embeddings": [doc["embedding"]],
                            "metadatas": [{"document_id": "d", "source": "handbook", "chunk_index": 0,
                                           "sparse_embedding": doc["sparse_embedding"]}]}
    snapshot = tmp_path / "snapshot.sqlite"
    result = dry_run(snapshot)
    assert result["documents_t"]["records"] == result["documents_t"]["batches"] == 1
    assert dry_run(snapshot) == result
    col.get.assert_called_once()
    target.assert_not_called()
    with sqlite3.connect(snapshot) as db:
        assert json.loads(db.execute("SELECT payload FROM docs").fetchone()[0]) == doc


def test_selector_binds_the_same_api_for_worker_and_ask(monkeypatch):
    import importlib
    from app.services import chroma_vector, pinecone_vector, vector

    names = ("store_document_chunks", "search_document_chunks",
             "get_semantic_question_cache", "save_semantic_question_cache")
    try:
        for name, adapter in [("pinecone", pinecone_vector), ("chroma", chroma_vector)]:
            monkeypatch.setenv("VECTOR_BACKEND", name)
            importlib.reload(vector)
            assert all(getattr(vector, fn) is getattr(adapter, fn) for fn in names)
    finally:
        monkeypatch.setenv("VECTOR_BACKEND", "chroma")
        importlib.reload(vector)
