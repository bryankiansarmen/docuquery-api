import json
from threading import Barrier

import httpx
import pytest

from app.db.pinecone import DocumentIndex, batches, encode, identifier, make_document
from app.services import pinecone_vector
from app.services.pinecone_vector import grouped_ranks, ranked_chunks, get_semantic_question_cache


def document(rid="chunk"):
    return make_document(rid, "leave policy", {"source": "handbook", "document_id": "d", "chunk_index": 0, "page": 1},
                         [0.125] * 1024, {"indices": [1, 7], "values": [0.3, 0.7]})


def test_rank_fuses_both_retrievers_and_uses_zero_based_ranks():
    dense = [{"_id": rid, "document_id": doc} for rid, doc in [("a", "1"), ("b", "1"), ("c", "2"), ("d", "3")]]
    sparse = [dense[1], dense[0], dense[2]]
    result = grouped_ranks(dense, sparse, 5)
    # "d" is dense-only but must still be returned.
    assert [rid for rid, _ in result] == ["a", "c", "d"]
    assert result[0][1] == pytest.approx(-0.0165847)


def test_rank_keeps_dense_hits_when_sparse_returns_nothing():
    dense = [{"_id": "a", "document_id": "1"}, {"_id": "b", "document_id": "2"}]

    result = grouped_ranks(dense, [], 5, dedupe=False)

    assert [rid for rid, _ in result] == ["a", "b"]


def test_rank_keeps_sparse_hits_when_dense_returns_nothing():
    sparse = [{"_id": "a", "document_id": "1"}, {"_id": "b", "document_id": "2"}]

    result = grouped_ranks([], sparse, 5, dedupe=False)

    assert [rid for rid, _ in result] == ["a", "b"]


def test_upload_retry_only_embeds_and_writes_missing_chunks(mocker):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.fetch.return_value = {"d-v2-1": {"document_id": "d"}}
    expected = document("d-v2-0")
    dense = mocker.patch.object(pinecone_vector, "embed_texts", return_value=[expected["embedding"]])
    index.embed_sparse.return_value = [expected["sparse_embedding"]]
    chunks = [{"index": 0, "text": "leave policy", "page": 1},
              {"index": 1, "text": "existing chunk", "page": 1}]

    assert pinecone_vector.store_document_chunks(chunks, "handbook", "d", "org")
    index.fetch.assert_called_once_with("pc_sparse_v0_test_documents_org", ["d-v2-0", "d-v2-1"], ["document_id"])
    dense.assert_called_once_with(["leave policy"], model="baai/bge-m3")
    index.embed_sparse.assert_called_once_with(["leave policy"], "passage")
    index.upsert.assert_called_once_with("pc_sparse_v0_test_documents_org", [expected])


def test_upload_creates_a_namespace_on_first_write(mocker):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    request = httpx.Request("POST", "https://example.invalid")
    index.fetch.side_effect = httpx.HTTPStatusError(
        "missing", request=request, response=httpx.Response(404, request=request)
    )
    expected = document("d-v2-0")
    mocker.patch.object(pinecone_vector, "embed_texts", return_value=[expected["embedding"]])
    index.embed_sparse.return_value = [expected["sparse_embedding"]]

    assert pinecone_vector.store_document_chunks(
        [{"index": 0, "text": "leave policy", "page": 1}], "handbook", "d", "org"
    )
    index.upsert.assert_called_once_with("pc_sparse_v0_test_documents_org", [expected])


def test_upload_failure_is_reported(mocker):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.fetch.side_effect = RuntimeError("boom")

    assert not pinecone_vector.store_document_chunks(
        [{"index": 0, "text": "leave policy", "page": 1}], "handbook", "d", "org"
    )


def index_over_http(monkeypatch, sparse_rows):
    """The real index client; only the network is fake. Returns it with the upserted documents."""
    upserted = []

    def reply(request):
        body = json.loads(request.content)
        if request.url.path == "/embed":
            rows = [sparse_rows[item["text"]] for item in body["inputs"]]
            return httpx.Response(200, json={"model": body["model"], "data": [
                {"sparse_indices": indices, "sparse_values": values} for indices, values in rows]})
        if request.url.path.endswith("/fetch"):
            return httpx.Response(200, json={"documents": {}})
        assert request.url.path.endswith("/upsert")
        upserted.extend(body["documents"])
        return httpx.Response(200, json={"upserted_count": len(body["documents"])})

    monkeypatch.setenv("PINECONE_API_KEY", "fixture")
    monkeypatch.setenv("PINECONE_INDEX_HOST", "test.svc.use1.pinecone.io")
    index = DocumentIndex()
    index.http.close()
    index.http = httpx.Client(base_url=f"https://{index.host}", transport=httpx.MockTransport(reply))
    monkeypatch.setattr(pinecone_vector, "get_index", lambda: index)
    monkeypatch.setattr(pinecone_vector, "embed_texts", lambda texts, model: [[0.125] * 1024 for _ in texts])
    return index, upserted


def test_upload_skips_a_chunk_without_a_sparse_vector(monkeypatch, mocker):
    _, upserted = index_over_http(monkeypatch, {"leave policy": ([1], [0.5]), "x": ([], []), "end": ([2], [0.5])})
    log = mocker.patch.object(pinecone_vector, "logger")
    chunks = [{"index": i, "text": text, "page": 1} for i, text in enumerate(["leave policy", "x", "end"])]

    assert pinecone_vector.store_document_chunks(chunks, "handbook", "d", "org")

    assert [doc["_id"] for doc in upserted] == ["d-v2-0", "d-v2-2"]
    assert all(doc["sparse_embedding"]["indices"] for doc in upserted)
    message, *values = log.warning.call_args.args
    assert "Skipped 1 of 3 chunks" in message.format(*values)


def test_upload_fails_when_no_chunk_can_be_stored(monkeypatch):
    _, upserted = index_over_http(monkeypatch, {"x": ([], [])})

    assert not pinecone_vector.store_document_chunks([{"index": 0, "text": "x", "page": 1}], "handbook", "d", "org")
    assert upserted == []


def test_a_malformed_sparse_vector_is_still_an_error(monkeypatch):
    index, _ = index_over_http(monkeypatch, {"x": ([1, 1], [0.5, 0.5])})

    with pytest.raises(ValueError):
        index.embed_sparse(["x"], "passage")


def test_filtered_retrieval_returns_only_passage_text(mocker):
    doc = document()
    embed = mocker.patch.object(pinecone_vector, "_embed",
                                return_value=[(doc["embedding"], doc["sparse_embedding"])])
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [{"_id": "chunk", "document_id": "d"}]
    index.fetch.return_value = {"chunk": doc}

    assert pinecone_vector.search_document_chunks("leave?", "org", 1, "d") == [
        {"text": "leave policy", "page": 1}
    ]
    embed.assert_called_once_with(["leave?"], "query", None)
    index.fetch.assert_called_once_with(
        "pc_sparse_v0_test_documents_org", ["chunk"], ["text", "document_id", "page"]
    )
    index.fetch.return_value = {"chunk": {**doc, "document_id": "another-document"}}
    with pytest.raises(pinecone_vector.VectorSearchError):
        pinecone_vector.search_document_chunks("leave?", "org", 1, "d")


def test_document_scoped_search_keeps_multiple_chunks_from_one_document(mocker):
    doc = document()
    dense = [{"_id": f"chunk-{i}", "document_id": "d"} for i in range(5)]
    sparse = list(reversed(dense))
    mocker.patch.object(pinecone_vector, "_embed",
                        return_value=[(doc["embedding"], doc["sparse_embedding"])])
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = dense
    index.fetch.return_value = {
        row["_id"]: {"text": f"text {i}", "document_id": "d"}
        for i, row in enumerate(dense)
    }

    chunks = pinecone_vector.search_document_chunks("leave?", "org", 5, "d")

    assert len(chunks) == 5


def one_hit_index(mocker, stored):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [{"_id": "chunk", "document_id": "d"}]
    index.fetch.return_value = {"chunk": stored}
    index.embed_sparse.return_value = [{"indices": [1], "values": [0.5]}]
    return index


def test_search_returns_page_none_for_older_chunks(mocker):
    one_hit_index(mocker, {"text": "leave policy", "document_id": "d"})

    result = pinecone_vector.search_document_chunks("leave?", "org", document_id="d", dense=[0.1] * 1024)

    assert result == [{"text": "leave policy", "page": None}]


def test_search_returns_float_pages_as_integers(mocker):
    one_hit_index(mocker, {"text": "leave policy", "document_id": "d", "page": 3.0})

    result = pinecone_vector.search_document_chunks("leave?", "org", document_id="d", dense=[0.1] * 1024)

    assert result[0]["page"] == 3
    assert type(result[0]["page"]) is int


def test_search_reuses_a_given_embedding(mocker):
    index = one_hit_index(mocker, {"text": "leave policy", "document_id": "d"})
    embed_texts = mocker.patch.object(pinecone_vector, "embed_texts")

    pinecone_vector.search_document_chunks("leave?", "org", document_id="d", dense=[0.1] * 1024)

    embed_texts.assert_not_called()
    index.embed_sparse.assert_called_once_with(["leave?"], "query")
    dense_queries = [c.args[2] for c in index.search.call_args_list if c.args[1] == "embedding"]
    assert dense_queries == [[0.1] * 1024]


def test_search_returns_eight_chunks_by_default(mocker):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [{"_id": f"chunk-{i}", "document_id": "d"} for i in range(10)]
    index.fetch.return_value = {f"chunk-{i}": {"text": "t", "document_id": "d"} for i in range(10)}
    index.embed_sparse.return_value = [{"indices": [1], "values": [0.5]}]

    result = pinecone_vector.search_document_chunks("leave?", "org", document_id="d", dense=[0.1] * 1024)

    assert len(result) == 8


def test_embed_question_returns_the_dense_vector(mocker):
    embed = mocker.patch.object(pinecone_vector, "embed_texts", return_value=[[0.1] * 1024])

    assert pinecone_vector.embed_question("leave?") == [0.1] * 1024
    embed.assert_called_once_with(["leave?"], model="baai/bge-m3")


def test_embed_question_failure_raises_search_error(mocker):
    mocker.patch.object(pinecone_vector, "embed_texts", side_effect=RuntimeError("boom"))

    with pytest.raises(pinecone_vector.VectorSearchError):
        pinecone_vector.embed_question("leave?")


def test_search_failure_is_not_silently_empty(mocker):
    mocker.patch.object(pinecone_vector, "_embed", side_effect=ValueError("bad embedding"))

    with pytest.raises(pinecone_vector.VectorSearchError):
        pinecone_vector.search_document_chunks("leave?", "org")


def test_document_round_trip_and_lossless_limits():
    doc = document()
    assert json.loads(encode(doc)) == doc
    with pytest.raises(ValueError):
        make_document("id", "x" * 41000, {}, doc["embedding"], doc["sparse_embedding"])
    with pytest.raises(ValueError):
        make_document("id", "", {"nested": {"x": 1}}, doc["embedding"], doc["sparse_embedding"])
    with pytest.raises(ValueError):
        make_document("id", "text", {"embedding": [1]}, doc["embedding"], doc["sparse_embedding"])
    with pytest.raises(ValueError):
        make_document("id", "text", {}, [0.1], doc["sparse_embedding"])


@pytest.mark.parametrize("value", ["", "café", "a\0b", "x" * 513])
def test_identifier_rejects_invalid_records_and_namespaces(value):
    with pytest.raises(ValueError):
        identifier(value)


def test_batches_split_at_the_record_limit():
    docs = [{"x": "a"} for _ in range(1001)]

    assert [len(batch) for batch in batches(docs)] == [1000, 1]
    with pytest.raises(ValueError):
        list(batches([{"x": "a" * 2_000_000}]))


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


def test_rest_delete_sends_ids_or_filter(monkeypatch):
    captured = {}

    def reply(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"deleted_count": 1})

    monkeypatch.setenv("PINECONE_API_KEY", "fixture")
    monkeypatch.setenv("PINECONE_INDEX_HOST", "test.svc.use1.pinecone.io")
    index = DocumentIndex()
    index.http.close()
    with httpx.Client(base_url="https://test.svc.use1.pinecone.io", transport=httpx.MockTransport(reply)) as http:
        index.http = http
        index.delete("documents_org1", ids=["a"])
        assert captured["path"] == "/namespaces/documents_org1/documents/delete"
        assert captured["body"] == {"ids": ["a"]}

        index.delete("documents_org1", filter={"document_id": {"$eq": "d"}})
        assert captured["body"] == {"filter": {"document_id": {"$eq": "d"}}}

        with pytest.raises(ValueError):
            index.delete("documents_org1")


def semantic_hit(**overrides):
    hit = {"_score": 0.96, "text": "5M", "source": "f", "document_id": "d",
           "question": "Revenue in 2023?", "sources": '[{"page": 2, "excerpt": "x"}]'}
    return {**hit, **overrides}


@pytest.mark.parametrize("stored,asked,score,hit", [
    ("Revenue in 2023?", "What was revenue in 2023?", 0.96, True),
    ("Revenue in 2023?", "What was revenue in 2023?", 0.95, True),    # equal to the minimum score
    ("Revenue in 2023?", "What was revenue in 2023?", 0.94, False),   # below the minimum score
    ("Revenue in 2023?", "What was revenue in 2024?", 0.99, False),   # different numbers
    ("Revenue in 2023?", "What was revenue?", 0.99, False),           # number dropped
    ("What is in section 1.2?", "What is in section 2.1?", 0.99, False),
    ("Why did it grow 3.5%?", "Why did it grow 5.3%?", 0.99, False),
])
def test_semantic_cache_requires_a_close_match(mocker, stored, asked, score, hit):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [semantic_hit(_score=score, question=stored)]
    result = get_semantic_question_cache(asked, "d", "org", dense=[0.5] * 1024)
    assert (result == {"answer": "5M", "sources": [{"page": 2, "excerpt": "x"}]}) is hit
    assert (result is None) is not hit


def test_semantic_cache_minimum_score_is_configurable(mocker):
    mocker.patch.object(pinecone_vector, "SEMANTIC_CACHE_MIN_SCORE", 0.5)
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [semantic_hit(_score=0.6)]

    assert get_semantic_question_cache("Revenue in 2023?", "d", "org", dense=[0.5] * 1024)


@pytest.mark.parametrize("sources", [None, "not json", '{"page": 2}', '["x"]', "3", 7])
def test_semantic_cache_reads_unusable_sources_as_empty(mocker, sources):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    hit = semantic_hit(sources=sources)
    if sources is None:
        del hit["sources"]
    index.search.return_value = [hit]

    result = get_semantic_question_cache("Revenue in 2023?", "d", "org", dense=[0.5] * 1024)

    assert result == {"answer": "5M", "sources": []}


@pytest.mark.parametrize("overrides", [{"text": None}, {"text": 5}, {"question": None}, {"question": 5}])
def test_semantic_cache_treats_malformed_entries_as_a_miss(mocker, overrides):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [semantic_hit(**overrides)]
    log = mocker.patch.object(pinecone_vector, "logger")

    assert get_semantic_question_cache("Revenue in 2023?", "d", "org", dense=[0.5] * 1024) is None
    # A bad record is an ordinary miss, not something that looks like an outage.
    log.error.assert_not_called()


def test_semantic_cache_lookup_is_scoped_and_reuses_a_given_embedding(mocker):
    embed_texts = mocker.patch.object(pinecone_vector, "embed_texts")
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.return_value = [semantic_hit()]

    assert get_semantic_question_cache("Revenue in 2023?", "d", "org", dense=[0.5] * 1024)

    embed_texts.assert_not_called()
    namespace, field, vector, _, where, fields = index.search.call_args.args
    assert (namespace, field, vector) == ("pc_sparse_v0_test_v2_semantic_cache_org", "embedding", [0.5] * 1024)
    assert "sources" in fields
    assert {"document_id": {"$eq": "d"}} in where["$and"]
    created_filter = next(clause for clause in where["$and"] if "created_at" in clause)
    assert created_filter["created_at"]["$gte"] > 0


def index_holding(mocker, **namespaces):
    """An index that, like the real one, only returns records from the namespace asked for."""
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    index.search.side_effect = lambda namespace, *args: namespaces.get(namespace, [])
    return index


@pytest.mark.parametrize("old_tenant", ["org", "v2_org", "org_v2"])
def test_semantic_cache_never_returns_entries_of_the_old_format(mocker, old_tenant):
    # The old code cached follow-up answers too, so these may hold another conversation.
    old = semantic_hit()
    del old["sources"]
    index = index_holding(mocker, **{f"pc_sparse_v0_test_semantic_cache_{old_tenant}": [old]})

    assert get_semantic_question_cache("Revenue in 2023?", "d", "org", dense=[0.5] * 1024) is None
    index.search.assert_called_once()


def test_semantic_cache_reads_back_what_it_wrote(mocker):
    stored = {}
    index = index_holding(mocker)
    index.embed_sparse.return_value = [{"indices": [1], "values": [0.5]}]
    index.upsert.side_effect = lambda namespace, docs: stored.update({namespace: docs})
    index.search.side_effect = lambda namespace, *args: [{**doc, "_score": 1.0} for doc in stored.get(namespace, [])]

    pinecone_vector.save_semantic_question_cache("Who?", "Ana", "f.pdf", "d", "org", dense=[0.5] * 1024)

    assert get_semantic_question_cache("Who?", "d", "org", dense=[0.5] * 1024) == {"answer": "Ana", "sources": []}
    # The old entries stay where they are.
    assert "pc_sparse_v0_test_semantic_cache_org" not in {call.args[0] for call in index.delete.call_args_list}


def test_semantic_cache_expires_old_answers(mocker):
    mocker.patch("app.services.pinecone_vector.embed_texts", return_value=[[0.5] * 1024])
    index = mocker.patch("app.services.pinecone_vector.get_index").return_value
    index.search.return_value = [{
        "_score": 0.99,
        "text": "stale answer",
        "question": "old",
        "source": "file",
        "document_id": "doc-1",
        "created_at": 0,
    }]

    assert get_semantic_question_cache("new", "doc-1", "org") is None


def test_semantic_cache_write_uses_the_tenant_namespace(mocker):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    embed = mocker.patch.object(pinecone_vector, "embed_texts", return_value=[[0.1] * 1024])
    index.embed_sparse.return_value = [{"indices": [1], "values": [0.5]}]

    pinecone_vector.save_semantic_question_cache("question", "answer", "file.pdf", "doc-1", "org")

    # The vector must be the question's, not the answer's.
    embed.assert_called_once_with(["question"], model="baai/bge-m3")
    namespace, docs = index.upsert.call_args.args
    assert namespace == "pc_sparse_v0_test_v2_semantic_cache_org"
    assert docs[0]["text"] == "answer"
    assert docs[0]["question"] == "question"
    assert docs[0]["source"] == "file.pdf"
    assert docs[0]["document_id"] == "doc-1"
    assert docs[0]["created_at"] > 0
    assert docs[0]["sources"] == "[]"
    # Expired entries for this document are purged on write.
    delete_namespace = index.delete.call_args.args[0]
    assert delete_namespace == namespace
    assert index.delete.call_args.kwargs["filter"]["$and"][0] == {"document_id": {"$eq": "doc-1"}}


def test_semantic_cache_write_stores_sources_and_reuses_a_given_embedding(mocker):
    index = mocker.patch.object(pinecone_vector, "get_index").return_value
    embed_texts = mocker.patch.object(pinecone_vector, "embed_texts")
    index.embed_sparse.return_value = [{"indices": [1], "values": [0.5]}]
    sources = [{"page": 2, "excerpt": "x"}]

    pinecone_vector.save_semantic_question_cache(
        "question", "answer", "file.pdf", "doc-1", "org", sources=sources, dense=[0.1] * 1024
    )

    embed_texts.assert_not_called()
    namespace, docs = index.upsert.call_args.args
    assert namespace == "pc_sparse_v0_test_v2_semantic_cache_org"
    assert docs[0]["embedding"] == [0.1] * 1024
    assert json.loads(docs[0]["sources"]) == sources


def test_worker_and_ask_share_the_pinecone_adapter():
    from app import worker
    from app.services import answering

    assert worker.store_document_chunks is pinecone_vector.store_document_chunks
    assert answering.search_document_chunks is pinecone_vector.search_document_chunks
    assert answering.get_semantic_question_cache is pinecone_vector.get_semantic_question_cache
    assert answering.save_semantic_question_cache is pinecone_vector.save_semantic_question_cache
