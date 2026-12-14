# Design: Phase 2 Ingestion Upgrade (`upgrade-document-ingestion-docling-table`)

## Architecture Overview
1. **Parsing Layer (`preprocess/loader/docling_loader.py`)**:
   - `DoclingBaseLoader` adapts `docling.document_converter.DocumentConverter` (configured with `TableFormerMode.ACCURATE` when available) into a LangChain `BaseLoader` yielding `Document` objects with `heading_path`, `page_no`, `bbox`, and `parser="docling"`.
   - `PDFDocLoader` and `DocxDocLoader` use `DoclingBaseLoader` when `embedding.parser != "legacy"` and `docling` is importable, falling back cleanly to `PyMuPDFLoader` / `Docx2txtLoader`.
2. **Parent-Child Chunking (`preprocess/doc_embedding_job.py`)**:
   - Iterate over `parent_docs = list(documents)` (never mutating the iterated list) and collect `child_docs` separately before combining.
   - Attach `content_hash = sha256(page_content)`, `doc_id`, `chunk_id`, `parent_chunk_id`, `heading_path`, `page_no`, and `status = "INDEXED"`.
3. **BGE-M3 Hybrid Indexing (`preprocess/store/hybrid_indexer.py`)**:
   - `BGEM3HybridEncoder` wraps `FlagEmbedding.BGEM3FlagModel` (lazy-loaded) returning `{"dense": list[float], "sparse": {"indices": list[int], "values": list[float]}}`.
   - `HybridVectorIndexer` upserts `PointStruct` with named vectors `{"dense": ..., "sparse": SparseVector(...)}` into Qdrant, or delegates to `VectorStore.add_documents` when hybrid mode is disabled.
4. **Chunk-Level Diff (`preprocess/index_log/chunk_diff.py`)**:
   - `IndexLog` gains a `chunk_hashes` (`Text`, JSON dict `{chunk_id: content_hash}`) column (nullable for backward compatibility).
   - `compute_chunk_diff(previous_hashes, new_chunks)` returns `ChunkDiffResult(to_add, unchanged_ids, to_delete_ids)` by matching `content_hash` so unchanged chunks are not re-embedded.
