# Tasks: normalize-reranker-scores-document-embed

- [x] Update `api/embedding_routes.py` (`search_knowledge_base`) to pass `normalize=True` to `reranker.compute_score` (with sigmoid fallback) so `rerank_score` is in `[0.0, 1.0]` (verified: `pytest tests/test_search_normalize_and_doc_details.py` -> passed).
- [x] Add `GET /embedding/docs/{log_id}/details` in `api/embedding_routes.py` returning document metadata, O(1) Qdrant `chunk_count`, embedding config, and recent events (verified: `pytest tests/test_search_normalize_and_doc_details.py` -> passed).
- [x] [TEST] Add unit tests verifying `[0, 1]` score normalization and `/details` response, and run `pytest` (verified: `pytest tests/test_search_normalize_and_doc_details.py tests/test_auth_rbac.py` -> 5 passed).
