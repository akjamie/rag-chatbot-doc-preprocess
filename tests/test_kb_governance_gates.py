"""Tests for Phase 3: KB governance certification gates, QUARANTINED status, and 30/60/90d freshness."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine, inspect, text

from preprocess.doc_embedding_job import DocEmbeddingJob
from preprocess.governance.kb_governance import (
    compute_freshness_expiry,
    evaluate_quality_gate,
    is_certification_expired,
)
from preprocess.index_log import SourceType, Status
from preprocess.index_log.repositories import ensure_index_logs_schema


def test_tier1_missing_owner_quarantined_and_blocks_indexing():
    """AC1: Tier 1 document without owner is quarantined and DocEmbeddingJob skips indexing."""
    docs = [Document(page_content="Valid compliance text", metadata={})]
    res = evaluate_quality_gate(docs, {"tier": 1, "owner": "", "sensitivity": "restricted"})
    assert res.passed is False
    assert res.status == "QUARANTINED"
    assert any("owner" in r for r in res.reasons)

    job = DocEmbeddingJob.__new__(DocEmbeddingJob)
    job.logger = MagicMock()
    job.graph_store_enabled = False
    job.graph_store_helper = None
    job.index_log_helper = MagicMock()
    job.vector_store_helper = MagicMock()
    job.hybrid_indexer = MagicMock()
    job.config = MagicMock()
    job.config.get_embedding_config.return_value = {"archive_path": "data/archive"}

    mock_loader = MagicMock()
    mock_loader.load.return_value = docs
    mock_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
    log = SimpleNamespace(
        id="doc-t1",
        source="data/input/policy.pdf",
        source_type=SourceType.PDF.value,
        checksum="sum1",
        tier=1,
        owner=None,
        sensitivity="restricted",
        status=Status.PENDING,
        error_message=None,
    )
    with (
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_loader", return_value=mock_loader),
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_spliter", return_value=mock_splitter),
        patch("preprocess.doc_embedding_job.os.makedirs"),
    ):
        job._process_document(log)

    assert log.status == Status.QUARANTINED
    assert not job.hybrid_indexer.index_chunks.called

    # Tier 1 with owner present but sensitivity=None must ALSO be quarantined
    log_no_sens = SimpleNamespace(
        id="doc-t1-nosens",
        source="data/input/policy2.pdf",
        source_type=SourceType.PDF.value,
        checksum="sum2",
        tier=1,
        owner="alice",
        sensitivity=None,
        status=Status.PENDING,
        error_message=None,
    )
    with (
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_loader", return_value=mock_loader),
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_spliter", return_value=mock_splitter),
        patch("preprocess.doc_embedding_job.os.makedirs"),
    ):
        job._process_document(log_no_sens)
    assert log_no_sens.status == Status.QUARANTINED

    # Happy-path propagation + malformed acl_groups resilience
    log_ok = SimpleNamespace(
        id="doc-t1-ok",
        source="data/input/policy3.pdf",
        source_type=SourceType.PDF.value,
        checksum="sum3",
        tier=1,
        owner="alice",
        sensitivity="restricted",
        acl_groups="[eng, sec",
        status=Status.PENDING,
        error_message=None,
        chunk_hashes=None,
    )
    with (
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_loader", return_value=mock_loader),
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_spliter", return_value=mock_splitter),
        patch("preprocess.doc_embedding_job.os.makedirs"),
    ):
        job._process_document(log_ok)
    assert job.hybrid_indexer.index_chunks.called
    indexed_chunks = job.hybrid_indexer.index_chunks.call_args.args[0]
    assert indexed_chunks[0].metadata["owner"] == "alice"
    assert indexed_chunks[0].metadata["sensitivity"] == "restricted"
    assert indexed_chunks[0].metadata["tier"] == 1
    assert indexed_chunks[0].metadata["status"] == "INDEXED"
    assert isinstance(indexed_chunks[0].metadata["acl_groups"], list)


def test_quality_gate_quarantines_garbled_and_pii():
    """AC2: Empty, garbled, or PII-containing chunks are quarantined."""
    assert evaluate_quality_gate([], {"tier": 3}).status == "QUARANTINED"
    garbled = [Document(page_content="\ufffd\ufffd\ufffd\ufffd corrupted", metadata={})]
    assert evaluate_quality_gate(garbled, {"tier": 3}).status == "QUARANTINED"

    pii_doc = [Document(page_content="Employee SSN is 123-45-6789.", metadata={})]
    res_pii = evaluate_quality_gate(pii_doc, {"tier": 2})
    assert res_pii.passed is False
    assert res_pii.status == "QUARANTINED"

    clean_doc = [Document(page_content="Enterprise RAG architecture guide.", metadata={})]
    res_ok = evaluate_quality_gate(clean_doc, {"tier": 1, "owner": "alice", "sensitivity": "internal"})
    assert res_ok.passed is True
    assert res_ok.status == "INDEXED"


def test_freshness_tiers_and_governance_schema_migration():
    """AC3: 30/60/90d freshness tiers and idempotent governance column migration."""
    base = datetime(2026, 12, 1, tzinfo=UTC)
    assert (compute_freshness_expiry(1, base) - base) == timedelta(days=30)
    assert (compute_freshness_expiry(2, base) - base) == timedelta(days=60)
    assert (compute_freshness_expiry(3, base) - base) == timedelta(days=90)
    assert is_certification_expired(base - timedelta(days=1), now=base) is True
    assert is_certification_expired(base + timedelta(days=1), now=base) is False

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE index_logs (id VARCHAR(255) PRIMARY KEY, source VARCHAR(1024), "
                "source_type VARCHAR(128), checksum VARCHAR(255), status VARCHAR(128))"
            )
        )
    ensure_index_logs_schema(engine)
    cols = {col["name"] for col in inspect(engine).get_columns("index_logs")}
    for expected in (
        "chunk_hashes",
        "owner",
        "sensitivity",
        "tier",
        "certified_by",
        "certified_date",
        "certification_expiry",
        "supersedes",
        "acl_groups",
    ):
        assert expected in cols
    ensure_index_logs_schema(engine)
