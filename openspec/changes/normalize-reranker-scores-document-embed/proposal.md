# Proposal: Normalize Reranker Scores (0-1) and Add Document Details Endpoint

## Problem
1. `POST /embedding/search` calls `FlagReranker.compute_score(pairs)` without `normalize=True`, returning raw unbounded/negative logits (e.g., `-8.5` to `+8.5`) that confuse users in the Retrieval Playground.
2. `Corpus` UI currently uses `GET /embedding/docs/{log_id}/chunks` to dump raw chunks, which does not scale for large documents and omits document-level embedding/metadata/event details.

## Solution
1. Pass `normalize=True` to `reranker.compute_score(pairs, normalize=True)` (with sigmoid fallback if a custom reranker doesn't accept `normalize`), mapping `rerank_score` and `score` cleanly to `[0, 1]`.
2. Add `GET /embedding/docs/{log_id}/details` returning document metadata, Qdrant collection/vector config (`rag_docs_bge_m3`, `BAAI/bge-m3`, `dense (1024) + sparse`), O(1) Qdrant point `chunk_count` via `client.count()`, and recent lifecycle events.
