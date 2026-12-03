# Design: Phase 4 Contextual Retrieval & Canary (`index-time-contextual-retrieval-prefix-q`)

> **System Design Ground Truth**: Aligned with `rag_architecture_design.md §5` (Phase 4: Contextual Retrieval + Question Gen + Shadow index & Canary/Rollback `ragctl`).

## Architecture Overview
1. **Contextual Enrichment (`preprocess/enrichment/contextual_enricher.py`)**:
   - `ContextualChunkEnricher(llm=None, contextual_enabled=False, question_gen_enabled=False, timeout_s=10.0, max_retries=1)`:
     - **Idempotency**: If `chunk.metadata` already contains `raw_content` or `contextual_prefix`, skip re-prefixing.
     - **Privacy Gate**: If `chunk.metadata.get("sensitivity") in ("restricted", "confidential")`, bypass external `llm` calls and use deterministic local metadata enrichment only.
     - **Prefix & Searchable Questions**: Preserves `chunk.metadata["raw_content"] = chunk.page_content`. When `contextual_enabled`, prepends context prefix and sets `chunk.metadata["contextual_prefix"]`. When `question_gen_enabled`, populates `chunk.metadata["generated_questions"]` (1–3 questions) and appends `Questions:\n- ...` to `chunk.page_content`.
     - **Runtime Fallback**: On `llm` timeout or exception after `max_retries`, logs a warning and falls back to deterministic metadata prefix (`Document: {source} | Section: {heading_path}`) / heading-based questions without failing ingestion.
2. **Pipeline Integration (`preprocess/doc_embedding_job.py`)**:
   - Reads `contextual_retrieval.enabled` and `question_gen.enabled` from `CommonConfig` (both default `False` for no-op backward compatibility).
   - Applies `ContextualChunkEnricher.enrich_chunks(...)` after parent-child splitting and **before** `compute_chunk_diff` so `content_hash` reflects enriched `page_content`.
3. **Shadow Collection & Alias Manager (`preprocess/store/shadow_manager.py` + `scripts/ragctl.py`)**:
   - `ShadowCollectionManager(client, alias_name="rag_docs", config=None)`:
     - `create_shadow(shadow_name, dense_size=None)`: resolves `dense_size` from `CommonConfig` (`embedding.dense_size`, fallback `1024`) and creates a named-vector (`dense` + `sparse`) Qdrant collection.
     - `promote(shadow_name)`: validates `shadow_name` exists and has `points_count > 0` (raising `ValueError` otherwise). Checks if `alias_name` exists: if concrete collection exists (not an alias), raises `ValueError` with explicit cutover instructions (`create-shadow`, backfill, delete concrete collection, `promote`); if no alias exists yet, issues `[CreateAliasOperation]`; if alias exists, atomically issues `[DeleteAliasOperation, CreateAliasOperation]` via `client.update_collection_aliases`.
     - `rollback(target_collection)`: validates `target_collection` exists and atomically switches `alias_name -> target_collection`.
     - `status()`: returns current alias target and collection list.
   - `scripts/ragctl.py`: reads `QDRANT_URL` / `QDRANT_API_KEY` from environment/config (never logging credentials), exposes `create-shadow`, `promote`, `rollback`, `status`, returning exit code `0` on success and non-zero on validation/Qdrant errors.
4. **Cross-Repo Contract**:
   - Downstream `rag-chatbot` queries `collection_name="rag_docs"` transparently through the Qdrant alias and receives enriched `page_content` plus `raw_content` / `generated_questions` in payload metadata.
