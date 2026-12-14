# Tasks: index-time-contextual-retrieval-prefix-q

- [x] 1.1 Create `preprocess/enrichment/contextual_enricher.py` (`ContextualChunkEnricher` with Contextual Retrieval prefix, searchable `Questions:`, `raw_content`, idempotency, privacy gate for `restricted`/`confidential`, and LLM timeout/retry fallback). (test: tests/test_contextual_retrieval_and_canary.py)
- [x] 1.2 Wire `ContextualChunkEnricher` into `preprocess/doc_embedding_job.py` gated by `contextual_retrieval.enabled` and `question_gen.enabled` prior to `compute_chunk_diff`. (test: tests/test_contextual_retrieval_and_canary.py)
- [x] 1.3 Create `preprocess/store/shadow_manager.py` (`ShadowCollectionManager`) and `scripts/ragctl.py` CLI (`create-shadow`, `promote`, `rollback`, `status`) with config-driven `dense_size`, empty/missing/concrete-collection guards, and non-zero exit codes. (test: tests/test_contextual_retrieval_and_canary.py)
- [x] 1.4 Add unit tests in `tests/test_contextual_retrieval_and_canary.py` and run pytest. (test: tests/test_contextual_retrieval_and_canary.py) Verified: `17 passed, 4 warnings in 1.84s` (and `26 passed, 4 warnings in 19.17s` via `--noconftest` CI suite).
