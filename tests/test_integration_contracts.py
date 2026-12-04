"""Real SQLAlchemy (SQLite :memory:) and Qdrant (:memory:) contract integration tests."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http.models import Fusion, FusionQuery, Prefetch, SparseVector

from preprocess.index_log import SourceType, Status
from preprocess.index_log.index_log_helper import IndexLogHelper
from preprocess.index_log.repositories import IndexLogRepository
from preprocess.store.hybrid_indexer import HybridVectorIndexer
from preprocess.store.shadow_manager import ShadowCollectionManager


def test_real_sqlite_index_log_lifecycle(db_manager):
    """Contract test: real SQLAlchemy IndexLogRepository + IndexLogHelper against SQLite :memory:."""
    repo = IndexLogRepository(db_manager)
    helper = IndexLogHelper(repo)

    created = helper.create(
        source="docs/architecture.pdf",
        source_type=SourceType.PDF.value,
        checksum="sha256-arch-1",
        status=Status.PENDING.value,
        user_id="alice",
    )
    assert created.id is not None
    assert created.status == Status.PENDING.value

    found = helper.find_by_checksum("sha256-arch-1")
    assert found is not None
    assert found.source == "docs/architecture.pdf"

    found.status = Status.INDEXED.value
    helper.save(found)

    listed = helper.list_logs(page=1, page_size=10)
    assert len(listed) == 1
    assert listed[0].status == Status.INDEXED.value


def test_real_qdrant_memory_hybrid_collection_upsert_and_query():
    """Contract test: real QdrantClient(':memory:') hybrid collection, upsert, and RRF query."""
    client = QdrantClient(":memory:")
    fake_encoder = MagicMock()
    fake_encoder.encode_chunks.side_effect = lambda texts: [
        {
            "dense": [1.0, 0.0, 0.0, 0.0] if "RRF" in t else [0.0, 1.0, 0.0, 0.0],
            "sparse": {"indices": [1, 2], "values": [0.9, 0.4]} if "RRF" in t else {"indices": [3], "values": [0.8]},
        }
        for t in texts
    ]

    cfg = MagicMock()
    cfg.get_embedding_config.return_value = 4
    mgr = ShadowCollectionManager(client, alias_name="rag_docs", config=cfg)
    assert mgr.create_shadow("rag_docs_v2", dense_size=4) == 4
    assert client.collection_exists("rag_docs_v2")

    vector_store = SimpleNamespace(client=client, collection_name="rag_docs_v2")
    indexer = HybridVectorIndexer(vector_store=vector_store, hybrid_encoder=fake_encoder, hybrid_enabled=True)
    chunks = [
        Document(
            page_content="Qdrant RRF fusion combines dense and sparse vectors.",
            metadata={"source": "arch.pdf", "doc_id": "d1", "status": "INDEXED", "acl_groups": ["public"]},
        ),
        Document(
            page_content="PostgreSQL stores chat history checkpoints.",
            metadata={"source": "db.pdf", "doc_id": "d2", "status": "INDEXED", "acl_groups": ["eng"]},
        ),
    ]
    count = indexer.index_chunks(chunks)
    assert count == 2
    assert client.get_collection("rag_docs_v2").points_count == 2

    res = client.query_points(
        collection_name="rag_docs_v2",
        prefetch=[
            Prefetch(query=[1.0, 0.0, 0.0, 0.0], using="dense", limit=5),
            Prefetch(query=SparseVector(indices=[1, 2], values=[0.9, 0.4]), using="sparse", limit=5),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=2,
        with_payload=True,
    )
    points = getattr(res, "points", res)
    assert len(points) >= 1
    assert points[0].payload["metadata"]["doc_id"] == "d1"
