"""Tests for Phase 4: Contextual Retrieval prefix, Question Gen, DocEmbeddingJob integration, and ragctl canary."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from preprocess.doc_embedding_job import DocEmbeddingJob
from preprocess.enrichment.contextual_enricher import ContextualChunkEnricher
from preprocess.index_log import SourceType, Status
from preprocess.store.shadow_manager import ShadowCollectionManager
from scripts import ragctl


def test_contextual_enricher_prefix_questions_and_idempotency():
    """AC1: ContextualChunkEnricher prepends prefix, appends Questions:, preserves raw_content, and is idempotent."""
    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = [
        SimpleNamespace(content="Explains Qdrant RRF fusion in architecture docs."),
        SimpleNamespace(content="1. How does Qdrant fuse dense and sparse vectors?\n2. What is RRF?"),
    ]
    enricher = ContextualChunkEnricher(
        llm=fake_llm,
        contextual_enabled=True,
        question_gen_enabled=True,
    )
    chunk = Document(
        page_content="Qdrant combines dense and sparse Prefetch queries via RRF.",
        metadata={"source": "arch.pdf", "heading_path": "Hybrid Search", "sensitivity": "internal"},
    )

    enricher.enrich_chunks([chunk])
    first_content = chunk.page_content
    assert chunk.metadata["raw_content"] == "Qdrant combines dense and sparse Prefetch queries via RRF."
    assert first_content.startswith("[Explains Qdrant RRF fusion in architecture docs.]")
    assert "Questions:\n- How does Qdrant fuse dense and sparse vectors?" in first_content
    assert len(chunk.metadata["generated_questions"]) == 2

    # Second call must be idempotent
    enricher.enrich_chunks([chunk])
    assert chunk.page_content == first_content
    assert fake_llm.invoke.call_count == 2


def test_contextual_enricher_privacy_gate_and_runtime_fallback():
    """AC2: Restricted/confidential chunks bypass LLM; runtime LLM failures fall back deterministically."""
    failing_llm = MagicMock()
    failing_llm.invoke.side_effect = RuntimeError("LLM timeout")

    enricher = ContextualChunkEnricher(
        llm=failing_llm,
        contextual_enabled=True,
        question_gen_enabled=True,
        max_retries=1,
    )

    restricted_chunk = Document(
        page_content="Confidential executive compensation policy.",
        metadata={"source": "hr.pdf", "heading_path": "Comp", "sensitivity": "restricted"},
    )
    enricher.enrich_chunks([restricted_chunk])
    assert failing_llm.invoke.call_count == 0
    assert restricted_chunk.metadata["contextual_prefix"] == "Document: hr.pdf | Section: Comp"
    assert restricted_chunk.metadata["raw_content"] == "Confidential executive compensation policy."

    internal_chunk = Document(
        page_content="Fallback test content.",
        metadata={"source": "guide.pdf", "heading_path": "Intro", "sensitivity": "internal"},
    )
    enricher.enrich_chunks([internal_chunk])
    assert failing_llm.invoke.call_count == 4  # 2 attempts for prefix + 2 attempts for questions
    assert internal_chunk.metadata["contextual_prefix"] == "Document: guide.pdf | Section: Intro"
    assert len(internal_chunk.metadata["generated_questions"]) == 1


def test_shadow_manager_and_ragctl_canary_rollback():
    """AC2 (Shadow/CLI): Bootstrap alias, reject empty/concrete, promote, rollback, and CLI exit codes."""
    client = MagicMock()
    # Initially no alias and no concrete collection; shadow_v2 exists with 10 points; shadow_empty has 0
    client.collection_exists.side_effect = lambda name: name in ("rag_docs_v2", "rag_docs_empty", "rag_docs_v1")
    client.get_collection.side_effect = lambda name: SimpleNamespace(
        points_count=0 if name == "rag_docs_empty" else 10
    )
    aliases_state = {"target": None}
    client.get_aliases.side_effect = lambda: SimpleNamespace(
        aliases=(
            [SimpleNamespace(alias_name="rag_docs", collection_name=aliases_state["target"])]
            if aliases_state["target"]
            else []
        )
    )
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="rag_docs_v1"), SimpleNamespace(name="rag_docs_v2")]
    )

    def _update_aliases(change_aliases_operations):
        for op in change_aliases_operations:
            if getattr(op, "create_alias", None):
                aliases_state["target"] = op.create_alias.collection_name

    client.update_collection_aliases.side_effect = _update_aliases

    cfg = MagicMock()
    cfg.get_embedding_config.return_value = 768
    mgr = ShadowCollectionManager(client, alias_name="rag_docs", config=cfg)

    assert mgr.create_shadow("rag_docs_v2") == 768

    # Reject empty shadow collection
    with pytest.raises(ValueError, match="empty"):
        mgr.promote("rag_docs_empty")
    assert ragctl.main(["promote", "rag_docs_empty"], client=client) == 1

    # Bootstrap alias when missing (1 CreateAliasOperation, no DeleteAliasOperation)
    assert ragctl.main(["promote", "rag_docs_v2"], client=client) == 0
    first_ops = client.update_collection_aliases.call_args.kwargs["change_aliases_operations"]
    assert len(first_ops) == 1
    assert aliases_state["target"] == "rag_docs_v2"

    # Rollback atomically (Delete + Create)
    assert ragctl.main(["rollback", "rag_docs_v1"], client=client) == 0
    rb_ops = client.update_collection_aliases.call_args.kwargs["change_aliases_operations"]
    assert len(rb_ops) == 2
    assert aliases_state["target"] == "rag_docs_v1"

    assert ragctl.main(["status"], client=client) == 0

    # Reject if concrete rag_docs collection exists instead of alias
    aliases_state["target"] = None
    client.collection_exists.side_effect = lambda name: name in ("rag_docs", "rag_docs_v2")
    with pytest.raises(ValueError, match="concrete collection"):
        mgr.promote("rag_docs_v2")


def test_doc_embedding_job_contextual_enrichment_gated():
    """AC3: DocEmbeddingJob applies ContextualChunkEnricher before compute_chunk_diff only when enabled."""
    def _run_job(ctx_enabled: bool):
        job = DocEmbeddingJob.__new__(DocEmbeddingJob)
        job.logger = MagicMock()
        job.graph_store_enabled = False
        job.graph_store_helper = None
        job.index_log_helper = MagicMock()
        job.vector_store_helper = MagicMock()
        job.hybrid_indexer = MagicMock()
        job.config = MagicMock()

        def _get_cfg(key=None, default=None):
            if key is None:
                return {"archive_path": "data/archive"}
            return {
                "contextual_retrieval.enabled": ctx_enabled,
                "question_gen.enabled": ctx_enabled,
            }.get(key, default)

        job.config.get_embedding_config.side_effect = _get_cfg

        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="Raw body text.", metadata={"heading_path": "Sec 1"})
        ]
        mock_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
        log = SimpleNamespace(
            id="doc-ctx-1",
            source="data/input/ctx.pdf",
            source_type=SourceType.PDF.value,
            checksum="sum-ctx",
            tier=3,
            owner="alice",
            sensitivity="internal",
            status=Status.PENDING,
            error_message=None,
            chunk_hashes=None,
        )
        with (
            patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_loader", return_value=mock_loader),
            patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_spliter", return_value=mock_splitter),
            patch("preprocess.doc_embedding_job.os.makedirs"),
        ):
            job._process_document(log)
        return job.hybrid_indexer.index_chunks.call_args.args[0]

    disabled_chunks = _run_job(False)
    assert "raw_content" not in disabled_chunks[0].metadata
    assert disabled_chunks[0].page_content == "Raw body text."

    enabled_chunks = _run_job(True)
    assert enabled_chunks[0].metadata["raw_content"] == "Raw body text."
    assert "Questions:" in enabled_chunks[0].page_content


def test_contextual_enricher_real_sleep_timeout_and_fail_closed_and_empty_chunk():
    """R1-#4, R1-#6, Advisory #1: Real sleeping call times out promptly, empty chunk doesn't crash, missing/secret sensitivity bypasses LLM."""
    slow_llm = MagicMock()

    def _slow_invoke(_prompt):
        time.sleep(0.4)
        return SimpleNamespace(content="Too late")

    slow_llm.invoke.side_effect = _slow_invoke
    enricher = ContextualChunkEnricher(
        llm=slow_llm,
        contextual_enabled=True,
        question_gen_enabled=True,
        timeout_s=0.05,
        max_retries=0,
    )

    chunk = Document(
        page_content="Fast fallback test.",
        metadata={"source": "doc.pdf", "heading_path": "Sec", "sensitivity": "internal"},
    )
    t0 = time.monotonic()
    enricher.enrich_chunks([chunk])
    elapsed = time.monotonic() - t0
    assert elapsed < 0.25
    assert chunk.metadata["contextual_prefix"] == "Document: doc.pdf | Section: Sec"
    assert len(chunk.metadata["generated_questions"]) == 1

    # Fail-closed sensitivity gate: missing sensitivity and "secret" bypass LLM
    spy_llm = MagicMock()
    spy_enricher = ContextualChunkEnricher(
        llm=spy_llm,
        contextual_enabled=True,
        question_gen_enabled=True,
    )
    missing_sens = Document(page_content="No sensitivity label.", metadata={"source": "a.pdf"})
    secret_sens = Document(page_content="Secret label.", metadata={"source": "b.pdf", "sensitivity": "secret"})
    empty_chunk = Document(page_content="   \n  ", metadata={"source": "c.pdf", "sensitivity": "restricted"})
    spy_enricher.enrich_chunks([missing_sens, secret_sens, empty_chunk])
    assert spy_llm.invoke.call_count == 0
    assert empty_chunk.metadata["generated_questions"] == []


def test_doc_embedding_job_wires_llm_and_keeps_raw_content_diff_hash_stable():
    """R1-#1 & R1-#5: DocEmbeddingJob wires config.get_model('chatllm') and computes content_hash from raw_content."""
    def _run_with_llm(llm_prefix: str):
        job = DocEmbeddingJob.__new__(DocEmbeddingJob)
        job.logger = MagicMock()
        job.graph_store_enabled = False
        job.graph_store_helper = None
        job.index_log_helper = MagicMock()
        job.vector_store_helper = MagicMock()
        job.hybrid_indexer = MagicMock()
        job.config = MagicMock()

        fake_llm = MagicMock()
        fake_llm.invoke.side_effect = lambda prompt: (
            SimpleNamespace(content="1. What is this?")
            if "question" in str(prompt).lower()
            else SimpleNamespace(content=llm_prefix)
        )
        job.config.get_model.side_effect = lambda name: fake_llm if name == "chatllm" else None
        job.config.get_embedding_config.side_effect = lambda key=None, default=None: (
            {"archive_path": "data/archive"}
            if key is None
            else {"contextual_retrieval.enabled": True, "question_gen.enabled": True}.get(key, default)
        )

        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="Stable raw body.", metadata={"heading_path": "Sec 1"})
        ]
        mock_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
        log = SimpleNamespace(
            id="doc-llm-1",
            source="data/input/llm.pdf",
            source_type=SourceType.PDF.value,
            checksum="sum-llm",
            tier=3,
            owner="alice",
            sensitivity="internal",
            status=Status.PENDING,
            error_message=None,
            chunk_hashes=None,
        )
        with (
            patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_loader", return_value=mock_loader),
            patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_spliter", return_value=mock_splitter),
            patch("preprocess.doc_embedding_job.os.makedirs"),
        ):
            job._process_document(log)
        return fake_llm, job.hybrid_indexer.index_chunks.call_args.args[0][0]

    llm1, chunk1 = _run_with_llm("Prefix Alpha")
    llm2, chunk2 = _run_with_llm("Prefix Beta")
    assert llm1.invoke.call_count >= 2
    assert llm2.invoke.call_count >= 2
    assert chunk1.page_content != chunk2.page_content
    assert chunk1.metadata["content_hash"] == chunk2.metadata["content_hash"]


def test_shadow_manager_resolve_dense_size_and_rollback_guards():
    """R1-#3 & R1-#7: _resolve_dense_size reads embedding model dimension and rollback enforces symmetric guards."""
    client = MagicMock()
    cfg = MagicMock()
    cfg.get_embedding_config.return_value = None
    cfg.get_model.side_effect = lambda name: SimpleNamespace(dimension=1536) if name == "embedding" else None

    client.collection_exists.side_effect = lambda name: name in ("rag_docs_empty", "rag_docs_wrong_dim", "rag_docs_v1")
    client.get_collection.side_effect = lambda name: {
        "rag_docs_empty": SimpleNamespace(points_count=0, config=SimpleNamespace(params=SimpleNamespace(vectors={"dense": SimpleNamespace(size=1536)}))),
        "rag_docs_wrong_dim": SimpleNamespace(points_count=5, config=SimpleNamespace(params=SimpleNamespace(vectors={"dense": SimpleNamespace(size=768)}))),
        "rag_docs_v1": SimpleNamespace(points_count=5, config=SimpleNamespace(params=SimpleNamespace(vectors={"dense": SimpleNamespace(size=1536)}))),
    }[name]
    client.get_aliases.return_value = SimpleNamespace(
        aliases=[SimpleNamespace(alias_name="rag_docs", collection_name="rag_docs_v1")]
    )

    mgr = ShadowCollectionManager(client, alias_name="rag_docs", config=cfg)
    assert mgr.create_shadow("rag_docs_v2") == 1536

    with pytest.raises(ValueError, match="empty"):
        mgr.rollback("rag_docs_empty")
    with pytest.raises(ValueError, match="dimension mismatch"):
        mgr.rollback("rag_docs_wrong_dim")

    client.get_aliases.return_value = SimpleNamespace(aliases=[])
    client.collection_exists.side_effect = lambda name: name in ("rag_docs", "rag_docs_v1")
    with pytest.raises(ValueError, match="concrete collection"):
        mgr.rollback("rag_docs_v1")
