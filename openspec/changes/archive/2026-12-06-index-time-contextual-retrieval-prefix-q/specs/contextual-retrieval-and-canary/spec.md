# Delta Spec: Contextual Retrieval & Shadow Canary

## Purpose
Add index-time Contextual Retrieval prefixing, synthetic Question Gen enrichment, pipeline integration in `DocEmbeddingJob`, and zero-downtime Qdrant shadow collection canary/rollback via `ShadowCollectionManager` and `scripts/ragctl.py`.

## ADDED Requirements

### Requirement: Index-Time Contextual Retrieval Prefix and Question Gen
`ContextualChunkEnricher` SHALL prepend contextual prefixes, populate `chunk.metadata["generated_questions"]`, append a `Questions:` block to `page_content`, preserve `chunk.metadata["raw_content"]`, enforce idempotency, exclude `restricted`/`confidential` documents from external LLM calls, and fall back deterministically on runtime LLM errors/timeouts.

#### Scenario: Chunk is enriched with contextual prefix and searchable questions
- **GIVEN** a `Document` chunk with `source` and `heading_path` metadata and `ContextualChunkEnricher` enabled
- **WHEN** `enrich_chunks` is called twice on the same chunk
- **THEN** `chunk.metadata["raw_content"]` preserves the original text, `chunk.page_content` starts with the contextual prefix and appends `Questions:`, `chunk.metadata["generated_questions"]` is populated, and the second call is idempotent

#### Scenario: Runtime LLM failure or restricted sensitivity falls back deterministically
- **GIVEN** a chunk whose `llm` raises an exception/timeout OR whose `metadata.sensitivity == "restricted"`
- **WHEN** `enrich_chunks` executes
- **THEN** external `llm` is bypassed for `restricted` chunks, runtime errors fall back to the deterministic prefix/heuristic without raising, and `raw_content` is preserved

**Acceptance criteria**
- [ ] AC1: `ContextualChunkEnricher` prepends contextual prefix, appends `Questions:` to `page_content`, populates `generated_questions`, preserves `raw_content`, and is idempotent (test: tests/test_contextual_retrieval_and_canary.py)
- [ ] AC2: `ContextualChunkEnricher` bypasses external LLM for `restricted`/`confidential` chunks and falls back deterministically on runtime LLM errors/timeouts (test: tests/test_contextual_retrieval_and_canary.py)

### Requirement: Zero-Downtime Shadow Collection Promotion and Rollback (`ragctl`)
`ShadowCollectionManager` and `scripts/ragctl.py` SHALL create shadow collections using `CommonConfig` dense dimension, bootstrap or atomically swap Qdrant aliases, reject promotion of missing or empty shadow collections, refuse to overwrite concrete non-alias collections, and return non-zero CLI exit codes on error without logging credentials.

#### Scenario: Bootstrap first alias, promote shadow, reject empty collection, and rollback
- **GIVEN** a Qdrant client with no `rag_docs` alias yet, a populated `rag_docs_v2` (`points_count > 0`), and an empty `rag_docs_empty` (`points_count == 0`)
- **WHEN** `promote("rag_docs_empty")` is called, and then `promote("rag_docs_v2")` followed by `rollback("rag_docs_v1")`
- **THEN** `promote("rag_docs_empty")` raises `ValueError` (and `ragctl.py` exits non-zero), `promote("rag_docs_v2")` bootstraps the alias via `CreateAliasOperation`, and `rollback("rag_docs_v1")` atomically swaps back via `update_collection_aliases`

**Acceptance criteria**
- [ ] AC2: `ShadowCollectionManager` and `scripts/ragctl.py` support `create-shadow` (config-driven `dense_size`), `promote` (bootstrapping missing alias and rejecting missing/empty/concrete-conflict collections), `rollback`, and `status` with zero/non-zero CLI exit codes (test: tests/test_contextual_retrieval_and_canary.py)

### Requirement: Ingestion Pipeline Contextual Enrichment Integration
`DocEmbeddingJob._process_document` SHALL apply `ContextualChunkEnricher` when `contextual_retrieval.enabled` or `question_gen.enabled` is true before `compute_chunk_diff`, and act as a no-op when both flags are false.

#### Scenario: DocEmbeddingJob enriches chunks before chunk diff when enabled and skips when disabled
- **GIVEN** `DocEmbeddingJob._process_document` with `contextual_retrieval.enabled=True` (vs `False`)
- **WHEN** a document is processed
- **THEN** enriched `page_content` and `raw_content` are passed to `compute_chunk_diff` and indexed when enabled, and chunks remain untouched when disabled

**Acceptance criteria**
- [ ] AC3: `DocEmbeddingJob._process_document` gates `ContextualChunkEnricher` on `contextual_retrieval.enabled` / `question_gen.enabled` and runs enrichment before `compute_chunk_diff` (test: tests/test_contextual_retrieval_and_canary.py)

## Test Strategy
Unit tests in `tests/test_contextual_retrieval_and_canary.py` will verify:
1. `ContextualChunkEnricher`: LLM + deterministic fallback, runtime LLM exception fallback, `restricted`/`confidential` LLM bypass, `raw_content` + `generated_questions` + `Questions:` in `page_content`, and idempotency.
2. `ShadowCollectionManager` & `scripts/ragctl.py`: `create_shadow` dimension resolution, first-time alias bootstrap, rejecting empty (`points_count == 0`) or non-existent collections, concrete collection cutover error, atomic `promote`/`rollback`, and CLI non-zero exit codes.
3. `DocEmbeddingJob._process_document`: config-gated enrichment before `compute_chunk_diff` and disabled no-op behavior.
