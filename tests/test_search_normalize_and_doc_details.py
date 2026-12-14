"""Unit tests for normalized [0, 1] rerank scores and GET /embedding/docs/{id}/details."""

from __future__ import annotations

from datetime import datetime, UTC
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import app


def test_search_normalizes_negative_rerank_logits():
    client = TestClient(app)
    fake_pt = SimpleNamespace(
        id="p1",
        score=0.8,
        payload={
            "page_content": "Acme Inference uses bge-reranker-v2-m3",
            "metadata": {"log_index_id": "doc1", "source": "arch.txt", "source_type": "text"},
        },
    )
    fake_qdrant = MagicMock()
    fake_qdrant.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors={"dense": {}}, sparse_vectors={"sparse": {}}))
    )
    fake_qdrant.query_points.return_value = SimpleNamespace(points=[fake_pt])

    fake_vs = SimpleNamespace(client=fake_qdrant, collection_name="rag_docs_bge_m3")
    fake_embedder = MagicMock()
    fake_embedder.embed_query.return_value = [0.1] * 1024

    class LegacyReranker:
        def compute_score(self, pairs):
            return [-3.5]

    with patch("api.embedding_routes.base_config.get_vector_store", return_value=fake_vs), \
         patch("api.embedding_routes.base_config.get_model", side_effect=lambda t: fake_embedder if t == "embedding" else LegacyReranker()), \
         patch("api.embedding_routes.IndexLogRepository.find_by_id", return_value=None):
        resp = client.post("/embedding/search", json={"query": "Acme", "mode": "semantic", "rerank": True, "explain": True})

    assert resp.status_code == 200
    hit = resp.json()["hits"][0]
    assert 0.0 <= hit["rerank_score"] <= 1.0
    assert 0.0 <= hit["score"] <= 1.0


def test_get_document_details_o1_chunk_count_and_404():
    client = TestClient(app)
    with patch("api.embedding_routes.IndexLogRepository.find_by_id", return_value=None):
        resp_404 = client.get("/embedding/docs/missing-id/details")
    assert resp_404.status_code == 404

    fake_doc = SimpleNamespace(
        id="doc-1",
        source="data/archive/e2e.txt",
        source_type="text",
        status="COMPLETED",
        checksum="abc",
        created_at=datetime.now(UTC),
        created_by="admin",
        modified_at=datetime.now(UTC),
        modified_by="admin",
        error_message=None,
        owner="ai-team",
        sensitivity="internal",
        tier=1,
        certified_by=None,
        certified_date=None,
        certification_expiry=None,
        supersedes=None,
        acl_groups=None,
        refresh_cron=None,
        labels='["domain:rag"]',
    )
    fake_qdrant = MagicMock()
    fake_qdrant.count.return_value = SimpleNamespace(count=6)
    fake_vs = SimpleNamespace(client=fake_qdrant, collection_name="rag_docs_bge_m3")

    with patch("api.embedding_routes.IndexLogRepository.find_by_id", return_value=fake_doc), \
         patch("api.embedding_routes.base_config.get_vector_store", return_value=fake_vs), \
         patch("api.embedding_routes.IndexEventRepository.list_events", return_value=([], 0)):
        resp = client.get("/embedding/docs/doc-1/details")

    assert resp.status_code == 200
    body = resp.json()
    assert body["document"]["id"] == "doc-1"
    assert body["embedding"]["chunk_count"] == 6
    assert body["embedding"]["collection_name"] == "rag_docs_bge_m3"
