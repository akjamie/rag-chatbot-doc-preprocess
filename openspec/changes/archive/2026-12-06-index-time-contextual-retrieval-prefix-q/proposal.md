# Proposal: Index-Time Contextual Retrieval, Question Gen, and Shadow Collection Canary (`ragctl`)

## Why
Chunking strips surrounding document context (reducing recall on pronoun/table-heavy chunks), and re-indexing into a live Qdrant collection risks downtime or broken retrieval if an index regression occurs.

## What Changes
- **Contextual Retrieval & Question Gen (`preprocess/enrichment/contextual_enricher.py`)**: `ContextualChunkEnricher` adds contextual prefixes + synthetic `generated_questions` to chunks prior to indexing (gated by config, with deterministic offline/no-LLM fallback).
- **Shadow Collection Canary & Rollback (`preprocess/store/shadow_manager.py`, `scripts/ragctl.py`)**: Atomic Qdrant collection alias management (`create-shadow`, `promote`, `rollback`, `status`) enabling zero-downtime index promotion and instant rollback.
- **Job Integration (`preprocess/doc_embedding_job.py`)**: Apply `ContextualChunkEnricher` when enabled before chunk diff/indexing.

## Impact
- Improves retrieval recall on context-dependent chunks and tables.
- Enables zero-downtime Qdrant index upgrades with instant alias rollback.
