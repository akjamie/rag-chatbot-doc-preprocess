# Spec: Normalized Rerank Scores & Document Embedding Details

## Purpose
Normalize cross-encoder reranker scores to [0, 1] and expose an O(1) document embedding details endpoint.

## ADDED Requirements

### Requirement: Normalized 0-1 rerank scores
`POST /embedding/search` MUST compute normalized `[0.0, 1.0]` reranker scores (`normalize=True` or sigmoid fallback) so `rerank_score` and `score` are never negative logits.

#### Scenario: Reranked search returns normalized 0-1 scores
- **GIVEN** indexed documents in `rag_docs_bge_m3` and `rerank=true`
- **WHEN** `POST /embedding/search` is called
- **THEN** every hit's `rerank_score` and `score` are floats in `[0.0, 1.0]`.

**Acceptance criteria**
- [ ] AC1: Every reranked hit returned by `POST /embedding/search` has `rerank_score` and `score` in `[0.0, 1.0]` (test: tests/test_search_normalize_and_doc_details.py)

### Requirement: O(1) Document details endpoint
`GET /embedding/docs/{log_id}/details` MUST return document metadata, embedding model/collection info, O(1) Qdrant `chunk_count`, and recent events without scrolling raw chunk text.

#### Scenario: Fetch document details for an indexed document
- **GIVEN** an existing `log_id` in `IndexLogRepository`
- **WHEN** `GET /embedding/docs/{log_id}/details` is requested
- **THEN** HTTP `200` returns document metadata, `embedding` summary (`collection_name`, `embedding_model`, `chunk_count`), and `recent_events`.

**Acceptance criteria**
- [ ] AC2: `GET /embedding/docs/{log_id}/details` returns `document`, `embedding` (`collection_name`, `embedding_model`, `chunk_count`), and `recent_events` in O(1) without scrolling chunk bodies (test: tests/test_search_normalize_and_doc_details.py)

## Test Strategy
- Pytest unit tests in `tests/test_search_normalize_and_doc_details.py` verifying `[0.0, 1.0]` rerank score normalization (including negative logit sigmoid fallback) and `GET /embedding/docs/{log_id}/details` (`200` + `404`).
