# Delta Spec: Document Ingestion Hybrid Upgrade

## Purpose
Upgrade the document ingestion pipeline to support layout-aware Docling parsing (TableFormer v2), bug-free parent-child chunking, single-pass BGE-M3 dense+sparse hybrid indexing, and chunk-level `content_hash` diffing to improve table QA fidelity and reduce re-indexing cost.

## ADDED Requirements

### Requirement: Layout-Aware Document Parsing with Docling and Fallback
The ingestion pipeline SHALL support layout-aware parsing via Docling (preserving tables, `heading_path`, `page_no`, and `bbox` metadata) and SHALL fall back to legacy `PyMuPDFLoader`/`Docx2txtLoader` when `docling` is unavailable or configured as `legacy`.

#### Scenario: Docling parses PDF with structured metadata
- **GIVEN** a PDF file and an available or mocked `docling` converter
- **WHEN** `DoclingBaseLoader.load()` is called
- **THEN** returned `Document` objects contain `heading_path`, `page_no`, and `parser == "docling"` metadata

#### Scenario: Graceful fallback when docling is unavailable
- **GIVEN** `docling` is not installed or `parser == "legacy"` is configured
- **WHEN** `PDFDocLoader.get_loader()` is called
- **THEN** it returns `PyMuPDFLoader` without raising `ImportError`

**Acceptance criteria**
- [ ] AC1: `DoclingBaseLoader` extracts `heading_path`, `page_no`, `bbox` (when present), and `parser="docling"` metadata (test: tests/test_docling_hybrid_ingestion.py)
- [ ] AC2: `PDFDocLoader` and `DocxDocLoader` fall back to `PyMuPDFLoader`/`Docx2txtLoader` when `docling` is not installed or `parser="legacy"` (test: tests/test_docling_hybrid_ingestion.py)

### Requirement: Safe Parent-Child Chunking Without In-Place Mutation
`DocEmbeddingJob._process_document` SHALL generate child chunks from parent chunks without mutating the iterated parent list and SHALL populate `doc_id`, `chunk_id`, `parent_chunk_id`, and `content_hash`.

#### Scenario: Parent and child chunks are produced deterministically
- **GIVEN** a document split into 2 parent chunks
- **WHEN** `DocEmbeddingJob._process_document` processes the document
- **THEN** each parent chunk is split into child chunks once without infinite or exponential growth, and each child references its parent's `chunk_id` via `parent_chunk_id`

**Acceptance criteria**
- [ ] AC3: Parent chunks are not mutated during child chunk generation, producing exact expected parent + child counts and `parent_chunk_id` linkage (test: tests/test_docling_hybrid_ingestion.py)

### Requirement: BGE-M3 Single-Pass Dense and Sparse Hybrid Indexing
The indexer SHALL encode chunks into both `dense` and `sparse` vectors via `BGEM3HybridEncoder` and upsert named vectors into Qdrant when hybrid indexing is enabled.

#### Scenario: Hybrid encoder produces dense and sparse payloads
- **GIVEN** a list of `Document` chunks and `BGEM3HybridEncoder` (real or mocked model)
- **WHEN** `HybridVectorIndexer.index_chunks` is called with hybrid encoding enabled
- **THEN** each chunk produces both a dense float vector and a sparse `{indices, values}` vector for Qdrant upsert

**Acceptance criteria**
- [ ] AC4: `BGEM3HybridEncoder.encode_chunks()` returns both `dense` float vectors and `sparse` `{indices, values}` dicts, and `HybridVectorIndexer.index_chunks()` upserts named vectors to Qdrant (test: tests/test_docling_hybrid_ingestion.py)

### Requirement: Chunk-Level Content Hash Diffing
Re-indexing an existing document SHALL compare chunk `content_hash` values against `IndexLog.chunk_hashes` so unchanged chunks are skipped and removed chunks are deleted.

#### Scenario: Only modified or new chunks are re-embedded
- **GIVEN** a previous `IndexLog.chunk_hashes` map with 3 chunk hashes where 2 match the new chunks and 1 was removed/replaced
- **WHEN** `compute_chunk_diff` compares the previous hashes against the new chunks
- **THEN** it marks 2 chunks as `unchanged_ids`, places only the new/modified chunk in `to_add`, and places the missing old chunk ID in `to_delete_ids`

**Acceptance criteria**
- [ ] AC5: `compute_chunk_diff` identifies `to_add`, `unchanged_ids`, and `to_delete_ids` by `content_hash` so unchanged chunks are skipped (test: tests/test_docling_hybrid_ingestion.py)

## Test Strategy
Unit tests in `tests/test_docling_hybrid_ingestion.py` will verify:
1. `DoclingBaseLoader` metadata extraction with mocked converter and fallback to `PyMuPDFLoader` / `Docx2txtLoader`.
2. `DocEmbeddingJob._process_document` parent-child chunking count, `parent_chunk_id`, and `content_hash` without list-mutation bugs.
3. `BGEM3HybridEncoder` and `HybridVectorIndexer` dense+sparse payload generation and Qdrant upsert calls.
4. `compute_chunk_diff` incremental add/unchanged/delete behavior.
