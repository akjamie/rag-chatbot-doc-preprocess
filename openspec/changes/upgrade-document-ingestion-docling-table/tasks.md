# Tasks: upgrade-document-ingestion-docling-table

- [x] 1.1 Create `preprocess/loader/docling_loader.py` with `DoclingBaseLoader` (TableFormer v2 support + `heading_path`, `page_no`, `bbox` extraction) and wire fallback in `PDFDocLoader` / `DocxDocLoader`.
- [x] 1.2 Add `preprocess/index_log/chunk_diff.py` (`compute_chunk_hash`, `compute_chunk_diff`) and add nullable `chunk_hashes` JSON column to `IndexLog`.
- [x] 1.3 Fix parent-child chunking in `preprocess/doc_embedding_job.py` (no list mutation during iteration) and integrate chunk-level diffing + structured chunk metadata.
- [x] 1.4 Create `preprocess/store/hybrid_indexer.py` (`BGEM3HybridEncoder` + `HybridVectorIndexer` for Qdrant dense+sparse named vectors) and wire into `VectorStoreHelper`.
- [x] 1.5 Add unit tests in `tests/test_docling_hybrid_ingestion.py` covering Docling loader & fallback, parent-child chunking, BGE-M3 dense+sparse indexing, and chunk-level diffing.
