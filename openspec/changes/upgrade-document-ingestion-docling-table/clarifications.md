# Clarifications: upgrade-document-ingestion-docling-table

> Requirement: "Upgrade document ingestion to Docling TableFormer v2, parent-child chunking, BGE-M3 dense+sparse hybrid indexing, and chunk-level index_logs diff"
> Mode: no-grill (self-settled)

## Requirement
"Upgrade document ingestion to Docling TableFormer v2, parent-child chunking, BGE-M3 dense+sparse hybrid indexing, and chunk-level index_logs diff"

## Settled decisions
1. **Docling Parser with Graceful Fallback**: Implement `DoclingDocumentLoader` supporting `docling.document_converter.DocumentConverter` (with TableFormer table extraction, `heading_path`, `page_no`, and `bbox` metadata), with automatic fallback to `PyMuPDFLoader` / `Docx2txtLoader` when `docling` is not installed or `embedding.parser == "legacy"`.
2. **Parent-Child Chunking Bug Fix**: Fix `DocEmbeddingJob._process_document` so child chunks are collected in a separate list rather than mutating `documents` during iteration, and populate `doc_id`, `chunk_id`, `parent_chunk_id`, `heading_path`, `page_no`, `content_hash`, and `status="INDEXED"`.
3. **BGE-M3 Single-Pass Dense + Sparse Hybrid Indexing**: Add `BGEM3HybridEncoder` (using `FlagEmbedding.BGEM3FlagModel` when enabled, with injectable/mockable interface for unit tests) and `VectorStoreHelper.upsert_hybrid_chunks` to write named `dense` and `sparse` vectors to Qdrant when `hybrid_indexing.enabled` is true, preserving standard `VectorStore.add_documents` compatibility otherwise.
4. **Chunk-Level `content_hash` Diff**: Add `compute_chunk_diff(previous_hashes, new_chunks)` to compute `added`, `unchanged`, and `removed` chunk IDs/hashes so only new/changed chunks are embedded and deleted chunks are removed from the vector store.

## Open questions
<!-- (none) -->
