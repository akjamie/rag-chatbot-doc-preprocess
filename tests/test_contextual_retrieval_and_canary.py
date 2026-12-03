"""Tests for Phase 4: Contextual Retrieval prefix, Question Gen, DocEmbeddingJob integration, and ragctl canary."""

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
