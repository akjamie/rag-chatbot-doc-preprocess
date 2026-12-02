# Proposal: Upgrade Document Ingestion to Docling, Parent-Child Chunking, BGE-M3 Hybrid Indexing, and Chunk-Level Diff

## Why
Current document ingestion uses basic `PyMuPDFLoader` text extraction (losing table structure and bounding boxes), mutates the `documents` list in-place while generating parent-child chunks in `DocEmbeddingJob._process_document`, indexes only dense vectors, and re-embeds the entire document on any update.

## What Changes
- **Docling Layout & TableFormer v2 Loader (`preprocess/loader/docling_loader.py`)**: Parse PDF/DOCX into Markdown/structured sections preserving tables, `heading_path`, `page_no`, and `bbox`, with graceful fallback to legacy loaders if `docling` is unavailable.
- **Parent-Child Chunking Fix (`preprocess/doc_embedding_job.py`)**: Fix in-place list mutation during child splitting and standardize chunk metadata (`doc_id`, `chunk_id`, `parent_chunk_id`, `content_hash`, `heading_path`, `page_no`, `status`).
- **BGE-M3 Hybrid Indexing (`preprocess/store/hybrid_indexer.py`, `preprocess/store/vector_store_helper.py`)**: Encode chunks once with `BGEM3FlagModel` into `dense` + `sparse` vectors and upsert named vectors to Qdrant.
- **Chunk-Level `index_logs` Diff (`preprocess/index_log/chunk_diff.py`, `preprocess/index_log/__init__.py`)**: Track chunk `content_hash` map on `IndexLog` and diff on re-index so unchanged chunks are skipped and removed chunks are deleted.

## Impact
- Improves table QA fidelity and hybrid lexical+semantic retrieval recall for `rag-chatbot`.
- Eliminates exponential/infinite chunking bug in `DocEmbeddingJob._process_document`.
- Reduces re-indexing embedding cost via chunk-level `content_hash` diffing.
