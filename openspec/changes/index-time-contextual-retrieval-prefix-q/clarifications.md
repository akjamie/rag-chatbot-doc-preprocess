# Clarifications: index-time-contextual-retrieval-prefix-q

> Requirement: "Add index-time Contextual Retrieval prefix, Question Gen enrichment, and shadow collection canary/rollback CLI ragctl"
> Mode: no-grill (self-settled)

## Requirement
"Add index-time Contextual Retrieval prefix, Question Gen enrichment, and shadow collection canary/rollback CLI ragctl"

## Settled decisions
1. **Index-Time Contextual Retrieval Prefix (`preprocess/enrichment/contextual_enricher.py`)**: Add `ContextualChunkEnricher` that prepends a concise situational context prefix (`doc_title`, `heading_path`, and optional LLM summary when `contextual_retrieval.enabled` is true) to chunk text before embedding, while preserving original `raw_content` in chunk metadata.
2. **Question Gen Enrichment**: Optionally generate 1–3 synthetic candidate questions per chunk (`generated_questions` metadata + searchable text) when `question_gen.enabled` is true, with deterministic heuristic fallback when no LLM is configured.
3. **Shadow Collection Canary & Rollback (`scripts/ragctl.py`)**: Provide `ragctl` CLI + `ShadowCollectionManager` supporting Qdrant alias operations: `create-shadow`, `promote` (atomic alias swap `rag_docs -> shadow`), `rollback` (atomic alias revert to previous collection), and `status`.

## Open questions
<!-- (none) -->
