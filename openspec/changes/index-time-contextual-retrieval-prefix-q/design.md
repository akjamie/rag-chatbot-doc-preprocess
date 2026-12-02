# Design: Phase 4 Contextual Retrieval & Canary (`index-time-contextual-retrieval-prefix-q`)

## Architecture Overview
1. **Contextual Enrichment (`preprocess/enrichment/contextual_enricher.py`)**:
   - `ContextualChunkEnricher(llm=None, contextual_enabled=False, question_gen_enabled=False)`:
     - Preserves `chunk.metadata["raw_content"] = chunk.page_content`.
     - If `contextual_enabled`: generates a concise context prefix via `llm` (or deterministic metadata prefix `Document: {source} | Section: {heading_path}` when `llm` is `None`) and prepends it to `chunk.page_content` + sets `chunk.metadata["contextual_prefix"]`.
     - If `question_gen_enabled`: generates up to 3 synthetic questions via `llm` (or heading/sentence heuristic fallback) and stores them in `chunk.metadata["generated_questions"]`.
2. **Shadow Collection & Alias Manager (`preprocess/store/shadow_manager.py` + `scripts/ragctl.py`)**:
   - `ShadowCollectionManager(client, alias_name="rag_docs")`:
     - `create_shadow(shadow_name, dense_size=1024)`: creates a named-vector (`dense` + `sparse`) Qdrant shadow collection.
     - `promote(shadow_name)`: atomically updates alias `alias_name -> shadow_name` via `client.update_collection_aliases(...)` (`DeleteAliasOperation` + `CreateAliasOperation`).
     - `rollback(target_collection)`: atomically switches `alias_name -> target_collection`.
     - `status()`: returns current alias target and available collections.
   - `scripts/ragctl.py`: argparse CLI exposing `create-shadow`, `promote`, `rollback`, and `status` subcommands.
