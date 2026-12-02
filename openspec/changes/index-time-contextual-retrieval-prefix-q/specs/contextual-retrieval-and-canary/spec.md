# Delta Spec: Contextual Retrieval & Shadow Canary

## Purpose
Add index-time Contextual Retrieval prefixing, synthetic Question Gen enrichment, and zero-downtime Qdrant shadow collection canary/rollback via `ShadowCollectionManager` and `scripts/ragctl.py`.

## ADDED Requirements

### Requirement: Index-Time Contextual Retrieval Prefix and Question Gen
`ContextualChunkEnricher` SHALL prepend contextual prefixes and attach `generated_questions` metadata when enabled, preserving `raw_content` in chunk metadata.

#### Scenario: Chunk is enriched with contextual prefix and generated questions
- **GIVEN** a `Document` chunk with `source` and `heading_path` metadata and `ContextualChunkEnricher` enabled
- **WHEN** `enrich_chunks` is called
- **THEN** `chunk.metadata["raw_content"]` preserves the original text, `chunk.page_content` starts with the contextual prefix, and `chunk.metadata["generated_questions"]` is populated

**Acceptance criteria**
- [ ] AC1: `ContextualChunkEnricher` prepends contextual prefix, preserves `raw_content`, and populates `generated_questions` (test: tests/test_contextual_retrieval_and_canary.py)

### Requirement: Zero-Downtime Shadow Collection Promotion and Rollback (`ragctl`)
`ShadowCollectionManager` and `scripts/ragctl.py` SHALL support creating shadow collections, atomically promoting them via Qdrant aliases, and rolling back to a previous collection.

#### Scenario: Promote shadow collection and rollback via Qdrant alias
- **GIVEN** a Qdrant client with `rag_docs` alias pointing to `rag_docs_v1` and a ready `rag_docs_v2` shadow collection
- **WHEN** `promote("rag_docs_v2")` and then `rollback("rag_docs_v1")` are executed
- **THEN** `client.update_collection_aliases` atomically switches the alias to `rag_docs_v2` and back to `rag_docs_v1`

**Acceptance criteria**
- [ ] AC2: `ShadowCollectionManager` and `scripts/ragctl.py` execute `create-shadow`, `promote`, `rollback`, and `status` cleanly (test: tests/test_contextual_retrieval_and_canary.py)

## Test Strategy
Unit tests in `tests/test_contextual_retrieval_and_canary.py` will verify:
1. `ContextualChunkEnricher` with both LLM-backed and deterministic fallback paths, preserving `raw_content`.
2. `ShadowCollectionManager` `create_shadow`, `promote`, `rollback`, `status`, and `scripts/ragctl.py` CLI invocation.
