# Tasks: index-time-contextual-retrieval-prefix-q

- [ ] 1.1 Create `preprocess/enrichment/contextual_enricher.py` (`ContextualChunkEnricher` for Contextual Retrieval prefix + Question Gen) and wire into `preprocess/doc_embedding_job.py`.
- [ ] 1.2 Create `preprocess/store/shadow_manager.py` (`ShadowCollectionManager`) and `scripts/ragctl.py` CLI (`create-shadow`, `promote`, `rollback`, `status`).
- [ ] 1.3 Add unit tests in `tests/test_contextual_retrieval_and_canary.py` and run pytest.
