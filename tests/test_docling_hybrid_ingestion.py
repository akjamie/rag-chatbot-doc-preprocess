"""Unit tests for Phase 2 ingestion upgrade: Docling, parent-child chunking, BGE-M3 hybrid, and chunk diff."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from preprocess.doc_embedding_job import DocEmbeddingJob
from preprocess.index_log import SourceType
from preprocess.index_log.chunk_diff import compute_chunk_diff, compute_chunk_hash
from preprocess.loader.docling_loader import DoclingBaseLoader
from preprocess.loader.docx_loader import DocxDocLoader
from preprocess.loader.pdf_loader import PDFDocLoader
from preprocess.store.hybrid_indexer import BGEM3HybridEncoder, HybridVectorIndexer


def test_docling_loader_extracts_layout_metadata_and_fallback(tmp_path):
    """Verify DoclingBaseLoader extracts heading_path/page_no/bbox and PDFDocLoader falls back cleanly."""
    sample_pdf = tmp_path / "sample.pdf"
    sample_pdf.write_bytes(b"%PDF-1.4\n")
    sample_docx = tmp_path / "sample.docx"
    sample_docx.write_bytes(b"PK\x03\x04")

    heading_item = SimpleNamespace(
        label="section_header",
        text="# Chapter 1",
        prov=[SimpleNamespace(page_no=1, bbox={"l": 10, "t": 10, "r": 200, "b": 30})],
    )
    sub_heading_item = SimpleNamespace(
        label="section_header",
        text="## Architecture Overview",
        prov=[SimpleNamespace(page_no=2, bbox={"l": 10, "t": 20, "r": 200, "b": 40})],
    )
    table_item = SimpleNamespace(
        label="table",
        text="| Layer | Purpose |\n| --- | --- |\n| L1 | Retrieval |",
        prov=[SimpleNamespace(page_no=2, bbox={"l": 10, "t": 50, "r": 300, "b": 150})],
    )
    fake_dl_doc = SimpleNamespace(
        iterate_items=lambda: [(heading_item, 1), (sub_heading_item, 2), (table_item, 2)]
    )
    fake_converter = SimpleNamespace(
        convert=lambda _path: SimpleNamespace(document=fake_dl_doc)
    )

    loader = DoclingBaseLoader("sample.pdf", converter_factory=lambda: fake_converter)
    docs = loader.load()

    assert len(docs) == 3
    assert docs[2].metadata["parser"] == "docling"
    assert docs[2].metadata["heading_path"] == "Chapter 1 > Architecture Overview"
    assert docs[2].metadata["page_no"] == 2
    assert docs[2].metadata["bbox"] == {"l": 10, "t": 50, "r": 300, "b": 150}
    assert docs[2].metadata["content_hash"]

    # Verify fallback when docling is unavailable
    with patch("preprocess.loader.pdf_loader.is_docling_available", return_value=False):
        pdf_loader = PDFDocLoader().get_loader(str(sample_pdf))
        assert pdf_loader.__class__.__name__ == "PyMuPDFLoader"

    with patch("preprocess.loader.docx_loader.is_docling_available", return_value=False):
        docx_loader = DocxDocLoader().get_loader(str(sample_docx))
        assert docx_loader.__class__.__name__ == "Docx2txtLoader"


def test_parent_child_chunking_no_mutation_and_incremental_diff():
    """Verify _process_document does not mutate parent_docs during iteration and applies chunk diff."""
    job = DocEmbeddingJob.__new__(DocEmbeddingJob)
    job.logger = MagicMock()
    job.graph_store_enabled = False
    job.graph_store_helper = None
    job.index_log_helper = MagicMock()
    job.vector_store_helper = MagicMock()
    job.hybrid_indexer = MagicMock()
    job.config = MagicMock()
    job.config.get_embedding_config.return_value = {"archive_path": "data/archive"}

    parent_1 = Document(page_content="A" * 120, metadata={"page_no": 1, "heading_path": "Intro"})
    parent_2 = Document(page_content="B" * 120, metadata={"page_no": 2, "heading_path": "Body"})
    mock_loader = MagicMock()
    mock_loader.load.return_value = [parent_1, parent_2]
    mock_splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=0)

    log = SimpleNamespace(
        id="doc-001",
        source="data/input/test.pdf",
        source_type=SourceType.PDF.value,
        checksum="abc123",
        chunk_hashes=None,
        error_message=None,
    )

    with (
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_loader", return_value=mock_loader),
        patch("preprocess.doc_embedding_job.DocumentLoaderFactory.get_spliter", return_value=mock_splitter),
        patch("preprocess.doc_embedding_job.os.makedirs"),
    ):
        job._process_document(log)

    indexed_batches = [
        call.args[0] for call in job.hybrid_indexer.index_chunks.call_args_list
    ]
    indexed_docs = [doc for batch in indexed_batches for doc in batch]
    parents = [d for d in indexed_docs if d.metadata["chunk_type"] == "parent"]
    children = [d for d in indexed_docs if d.metadata["chunk_type"] == "child"]

    # 2 parents, each 120 chars split by chunk_size=80 -> 2 children per parent = 4 children
    assert len(parents) == 2
    assert len(children) == 4
    parent_ids = {p.metadata["chunk_id"] for p in parents}
    for child in children:
        assert child.metadata["parent_chunk_id"] in parent_ids
        assert child.metadata["doc_id"] == "doc-001"
        assert child.metadata["content_hash"]
    saved_hashes = json.loads(log.chunk_hashes)
    assert len(saved_hashes) == 6


def test_bgem3_hybrid_encoder_and_qdrant_upsert():
    """Verify BGEM3HybridEncoder produces dense+sparse vectors and HybridVectorIndexer upserts to Qdrant."""
    fake_model = MagicMock()
    fake_model.encode.return_value = {
        "dense_vecs": [[0.1, 0.2, 0.3]],
        "lexical_weights": [{"101": 0.75, "205": 0.42}],
    }
    encoder = BGEM3HybridEncoder(model=fake_model)
    encoded = encoder.encode_chunks(["hybrid search test"])

    assert len(encoded) == 1
    assert encoded[0]["dense"] == [0.1, 0.2, 0.3]
    assert encoded[0]["sparse"] == {"indices": [101, 205], "values": [0.75, 0.42]}

    fake_qdrant_store = MagicMock()
    fake_qdrant_store.client = MagicMock()
    fake_qdrant_store.client.collection_exists.return_value = False
    fake_qdrant_store.collection_name = "rag_docs"

    indexer = HybridVectorIndexer(
        fake_qdrant_store, hybrid_encoder=encoder, hybrid_enabled=True
    )
    count = indexer.index_chunks(
        [Document(page_content="hybrid search test", metadata={"chunk_id": "c-1"})]
    )

    assert count == 1
    fake_qdrant_store.client.create_collection.assert_called_once()
    assert fake_qdrant_store.client.create_payload_index.call_count == 4
    fake_qdrant_store.client.upsert.assert_called_once()
    upsert_kwargs = fake_qdrant_store.client.upsert.call_args.kwargs
    assert upsert_kwargs["collection_name"] == "rag_docs"
    point = upsert_kwargs["points"][0]
    assert point.vector["dense"] == [0.1, 0.2, 0.3]
    assert point.vector["sparse"].indices == [101, 205]


def test_compute_chunk_diff_incremental():
    """Verify unchanged chunks are skipped and removed chunks are marked for deletion."""
    prev = {
        "c-1": compute_chunk_hash("unchanged chunk one"),
        "c-2": compute_chunk_hash("unchanged chunk two"),
        "c-3": compute_chunk_hash("removed chunk three"),
    }
    new_chunks = [
        Document(page_content="unchanged chunk one", metadata={}),
        Document(page_content="unchanged chunk two", metadata={}),
        Document(page_content="brand new chunk four", metadata={"chunk_id": "c-4"}),
    ]

    diff = compute_chunk_diff(prev, new_chunks)
    assert diff.unchanged_ids == ["c-1", "c-2"]
    assert [c.page_content for c in diff.to_add] == ["brand new chunk four"]
    assert diff.to_delete_ids == ["c-3"]
    assert set(diff.new_hashes.keys()) == {"c-1", "c-2", "c-4"}


def test_chunk_diff_preserves_duplicate_content_chunks_and_schema_migration():
    """Verify duplicate-content chunks match 1-to-1 and legacy index_logs gets chunk_hashes column."""
    import pytest
    from sqlalchemy import create_engine, inspect, text
    from preprocess.index_log.repositories import ensure_index_logs_schema
    from preprocess.store.hybrid_indexer import ensure_hybrid_collection

    dup_hash = compute_chunk_hash("repeated header")
    prev = {"c-a": dup_hash, "c-b": dup_hash}
    new_chunks = [
        Document(page_content="repeated header", metadata={}),
        Document(page_content="repeated header", metadata={}),
    ]
    diff = compute_chunk_diff(prev, new_chunks)
    assert diff.unchanged_ids == ["c-a", "c-b"]
    assert diff.to_add == []
    assert diff.to_delete_ids == []

    # Verify idempotent column migration on legacy index_logs table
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
    assert "chunk_hashes" in cols
    ensure_index_logs_schema(engine)  # idempotent second call

    # Verify incompatible unnamed Qdrant collection fails loudly
    bad_client = MagicMock()
    bad_client.collection_exists.return_value = True
    bad_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=1024)))
    )
    with pytest.raises(ValueError, match="unnamed or incompatible vectors"):
        ensure_hybrid_collection(bad_client, "rag_docs")
