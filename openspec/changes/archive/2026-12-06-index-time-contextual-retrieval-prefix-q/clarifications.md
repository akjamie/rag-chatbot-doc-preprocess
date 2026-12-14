# Clarifications: index-time-contextual-retrieval-prefix-q

> Requirement: "Add index-time Contextual Retrieval prefix, Question Gen enrichment, and shadow collection canary/rollback CLI ragctl"
> Mode: no-grill (self-settled)

## Requirement
"Add index-time Contextual Retrieval prefix, Question Gen enrichment, and shadow collection canary/rollback CLI ragctl"

## Settled decisions
1. **Index-Time Contextual Retrieval Prefix (`preprocess/enrichment/contextual_enricher.py`)**: Add `ContextualChunkEnricher` that prepends a concise situational context prefix (`doc_title`, `heading_path`, and optional LLM summary when `contextual_retrieval.enabled` is true) to `page_content` before embedding, while preserving original `raw_content` in `chunk.metadata["raw_content"]`.
2. **Question Gen Enrichment**: When `question_gen.enabled` is true, generate 1–3 synthetic candidate questions per chunk, store them in `chunk.metadata["generated_questions"]`, and append a `Questions:` block to `page_content` (searchable text), with deterministic heading/sentence heuristic fallback when `llm` is `None` or fails at runtime.
3. **Privacy, Runtime Resilience & Idempotency**: Documents with `sensitivity` in `("restricted", "confidential")` never call an external LLM (deterministic local prefix only). LLM calls use a `10s` timeout and `1` retry max before falling back deterministically. `enrich_chunks` is idempotent if `raw_content` or `contextual_prefix` is already set.
4. **Pipeline Integration (`preprocess/doc_embedding_job.py`)**: Run `ContextualChunkEnricher` (gated by `contextual_retrieval.enabled` and `question_gen.enabled`, both default `False`) before `compute_chunk_diff` so enriched text drives `content_hash` diffing.
5. **Shadow Collection Canary & Rollback (`scripts/ragctl.py`)**: Provide `ragctl` CLI + `ShadowCollectionManager` supporting Qdrant alias operations: `create-shadow`, `promote` (atomic alias swap `rag_docs -> shadow`, rejecting missing/empty collections), `rollback`, and `status`, reading `QDRANT_URL`/`QDRANT_API_KEY` from env without logging secrets.

## Open questions
<!-- (none) -->
