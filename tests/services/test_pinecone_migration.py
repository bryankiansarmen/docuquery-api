import json
import sqlite3
from threading import Barrier

import httpx
import pytest

from app.db.pinecone import DocumentIndex, make_document, encode
from app.services import pinecone_vector
from app.services.pinecone_vector import grouped_ranks, ranked_chunks, get_semantic_question_cache
from migrate_vectors import MigrationError, copy, dry_run, regenerate_sparse, same_record, verify_sparse_encoder


def document(rid="chunk"):
    return make_document(rid, "leave policy", {"source": "handbook", "document_id": "d", "chunk_index": 0},
                         [0.125] * 1024, {"indices": [1, 7], "values": [0.3, 0.7]})


@pytest.mark.parametrize("hosted", [False, True])
def test_regeneration_isolated_and_repeatable(mocker, hosted):
    ns = "documents_t"
    manifest = {ns: {"id": "collection", "count": 7}}
    baseline = {"collection_id": "collection", "question": "leave?", "query_vectors": {"sparse": {}}}
    sparse = {"indices": [3], "values": [0.25]}
    legacy = mocker.patch("migrate_vectors.sparse_vectors", return_value=[sparse])
    mocker.patch("migrate_vectors.source_client")
    mocker.patch("migrate_vectors.inventory", return_value=manifest)
    mocker.patch("migrate_vectors.verify_records", return_value=True)
    mocker.patch("migrate_vectors.compare_filters")
    replay = mocker.patch("migrate_vectors.verify_baseline")
    index = mocker.Mock(last_write_lsn={})
    index.embed_sparse.return_value = [sparse]
    with sqlite3.connect(":memory:") as db:
        db.executescript("CREATE TABLE state(key PRIMARY KEY,value); CREATE TABLE copied(ns PRIMARY KEY,last_id);"
                         "CREATE TABLE docs(ns,id,payload,PRIMARY KEY(ns,id));")
        for n in range(7):
            db.execute("INSERT INTO docs VALUES (?,?,?)", (ns, str(n), encode(document(str(n)))))
        db.commit()
        for _ in range(2):
            regenerate_sparse(db, index, {ns: {"records": 7}}, manifest, baseline, hosted=hosted)
        index.upsert.assert_called_once()
        target, docs = index.upsert.call_args.args
        assert target == replay.call_args.args[3] + ns and target != ns
        if hosted:
            assert target.startswith("pc_sparse_v0_")
            legacy.assert_not_called()
            index.embed_sparse.assert_any_call(["leave?"], "query")
            index.embed_sparse.assert_any_call(["leave policy"], "passage")
        assert replay.call_args.args[2]["query_vectors"]["sparse"] == sparse
        assert docs == [{**document(str(n)), "sparse_embedding": sparse} for n in range(7)]
        assert json.loads(db.execute("SELECT payload FROM docs WHERE id='0'").fetchone()[0]) == document("0")


def test_encoder_diagnostics_report_query_and_record_mismatch(mocker, capsys):
    doc = document()
    baseline = {"question": "private question", "query_vectors": {"sparse": doc["sparse_embedding"]}}
    mocker.patch("migrate_vectors.sparse_vectors",
                        return_value=[{"indices": [1, 8], "values": [0.8, 0.7]}])
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE docs(ns,id,payload)")
        db.execute("INSERT INTO docs VALUES ('documents_t','chunk',?)", (encode(doc),))
        with pytest.raises(MigrationError, match="Local SPLADE differs"):
            verify_sparse_encoder(db, baseline)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["sparse_mismatch"] for row in rows] == ["baseline_query", "record_1"]
    for row in rows:
        assert row["missing_ids"] == row["extra_ids"] == row["weights_outside_tolerance"] == 1
        assert row["max_weight_error"] == pytest.approx(0.5)


def test_rank_intersects_before_grouping_and_uses_zero_based_ranks():
    dense = [{"_id": rid, "document_id": doc} for rid, doc in [("a", "1"), ("b", "1"), ("c", "2"), ("d", "3")]]
    sparse = [dense[1], dense[0], dense[2]]
    result = grouped_ranks(dense, sparse, 5)
    assert [rid for rid, _ in result] == ["a", "c"]
    assert result[0][1] == pytest.approx(-0.0165847)


def test_upload_retry_only_embeds_and_writes_missing_chunks(mocker, monkeypatch):
    monkeypatch.setenv("PINECONE_NAMESPACE_PREFIX", "splade_test_")
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.fetch.return_value = {"d-1": {"document_id": "d"}}
    expected = document("d-0")
    dense = mocker.patch.object(pinecone_vector, "embed_texts", return_value=[expected["embedding"]])
    index.embed_sparse.return_value = [expected["sparse_embedding"]]
    chunks = [{"index": 0, "text": "leave policy"}, {"index": 1, "text": "existing chunk"}]

    assert pinecone_vector.store_document_chunks(chunks, "handbook", "d", "org")
    index.fetch.assert_called_once_with("splade_test_documents_org", ["d-0", "d-1"], ["document_id"])
    dense.assert_called_once_with(["leave policy"], model="baai/bge-m3")
    index.embed_sparse.assert_called_once_with(["leave policy"], "passage")
    index.upsert.assert_called_once_with("splade_test_documents_org", [expected])


def test_filtered_retrieval_returns_only_passage_text(mocker, monkeypatch):
    monkeypatch.delenv("PINECONE_NAMESPACE_PREFIX", raising=False)
    doc = document()
    embed = mocker.patch.object(pinecone_vector, "_embed",
                                return_value=[(doc["embedding"], doc["sparse_embedding"])])
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [{"_id": "chunk", "document_id": "d"}]
    index.fetch.return_value = {"chunk": doc}

    assert pinecone_vector.search_document_chunks("leave?", "org", 1, "d") == ["leave policy"]
    embed.assert_called_once_with(["leave?"], "query")
    index.fetch.assert_called_once_with("documents_org", ["chunk"], ["text", "document_id"])
    index.fetch.return_value = {"chunk": {**doc, "document_id": "another-document"}}
    assert pinecone_vector.search_document_chunks("leave?", "org", 1, "d") == []


def test_document_round_trip_and_lossless_limits():
    doc = document()
    assert same_record(doc, json.loads(encode(doc)))
    assert not same_record(doc, {**doc, "chunk_index": False})
    with pytest.raises(ValueError):
        make_document("id", "x" * 41000, {}, doc["embedding"], doc["sparse_embedding"])
    with pytest.raises(ValueError):
        make_document("id", "", {"nested": {"x": 1}}, doc["embedding"], doc["sparse_embedding"])


def test_hosted_inference_uses_control_plane_and_preserves_coordinate_weights(monkeypatch):
    model = "pinecone-sparse-english-v0"
    def reply(request):
        assert str(request.url) == "https://api.pinecone.io/embed"
        assert request.headers["Api-Key"] == "fixture"
        assert request.headers["X-Pinecone-Api-Version"] == "2025-10"
        body = json.loads(request.content)
        assert body["model"] == model and body["parameters"]["input_type"] == "query"
        assert body["inputs"] == [{"text": "leave?"}]
        return httpx.Response(200, json={"model": model, "data": [
            {"sparse_indices": [7, 1], "sparse_values": [0.7, 0.3]}]})

    monkeypatch.setenv("PINECONE_API_KEY", "fixture")
    monkeypatch.setenv("PINECONE_INDEX_HOST", "test.svc.use1.pinecone.io")
    index = DocumentIndex()
    headers = index.http.headers
    index.http.close()
    with httpx.Client(base_url=f"https://{index.host}", headers=headers, transport=httpx.MockTransport(reply)) as http:
        index.http = http
        assert index.embed_sparse(["leave?"], "query") == [{"indices": [1, 7], "values": [0.3, 0.7]}]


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


def test_cache_threshold_and_filename_filter(mocker, monkeypatch):
    monkeypatch.setenv("PINECONE_NAMESPACE_PREFIX", "splade_test_")
    mocker.patch("app.services.pinecone_vector.embed_texts", return_value=[[0.5] * 1024])
    index = mocker.patch("app.services.pinecone_vector.get_index").return_value
    hit = {"_score": 0.7, "text": "answer", "question": "old", "source": "file"}
    index.search.return_value = [hit]
    assert get_semantic_question_cache("new", "file", "org") is None
    hit["_score"] = 0.71
    assert get_semantic_question_cache("new", "file", "org")["answer"] == "answer"
    assert index.search.call_args.args[0] == "splade_test_semantic_cache_org"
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
        monkeypatch.setenv("PINECONE_NAMESPACE_PREFIX", "pc_sparse_v0_test_")
        for name, adapter in [("pinecone", pinecone_vector), ("chroma", chroma_vector)]:
            monkeypatch.setenv("VECTOR_BACKEND", name)
            importlib.reload(vector)
            assert all(getattr(vector, fn) is getattr(adapter, fn) for fn in names)
    finally:
        monkeypatch.setenv("VECTOR_BACKEND", "chroma")
        importlib.reload(vector)
