# Technical Design: bge-m3-domain-finetuning

> Requirement: "Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"

## 1. Context & Background
`rag-chatbot-doc-preprocess` already uses `BGEM3HybridEncoder` (`preprocess/store/hybrid_indexer.py`) and enforces KB governance and PII/secret gates in `preprocess/governance/kb_governance.py` with `Status` (`preprocess/index_log/__init__.py`) and `_LLM_SAFE_SENSITIVITIES` (`preprocess/enrichment/contextual_enricher.py`). This change adds an offline-safe fine-tuning and baseline-vs-tuned evaluation pipeline.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  CORPUS["INDEXED + public/internal Chunks & Golden Pairs"] --> MINER["BGEM3FineTuneDatasetBuilder (lexical default)"]
  MINER -->|"JSONL (query, pos, neg)"| TRAINER["BGEM3DomainTrainer (MultipleNegativesRankingLoss)"]
  TRAINER -->|"dry_run=True (loss=null) or sentence_transformers"| OUT["training_manifest.json / model_dir"]
  OUT --> CMP["BGEM3DomainTrainer.compare (baseline vs finetuned Recall@k, MRR)"]
```

## 3. Interface Contracts & Data Models
- Inline golden pair schema: `{"query": str, "expected_doc_ids": List[str], "tier": Optional[int], "sensitivity": Optional[str]}`
- `BGEM3FineTuneDatasetBuilder.build_triplets(corpus_docs, golden_pairs, num_negatives=2, similarity_fn=None) -> List[Dict[str, Any]]`
  - Default `similarity_fn=None` uses deterministic lexical token-overlap similarity (no model weight downloads).
- `BGEM3DomainTrainer.train(triplets_path, output_dir, epochs=2, batch_size=8, dry_run=False) -> Dict[str, Any]`
  - Uses `MultipleNegativesRankingLoss` (InfoNCE) via `sentence_transformers` when `dry_run=False`.
  - Writes `training_manifest.json` (`status`, `triplet_count`, `loss` [`null` in dry-run, `"MultipleNegativesRankingLoss"` otherwise], `model_name`, `epochs`, `batch_size`, `output_dir`).
- `BGEM3DomainTrainer.evaluate(eval_pairs, corpus_docs, retriever_fn, top_k=5) -> Dict[str, float]`
  - Returns `{"recall_at_k": float, "mrr": float, "evaluated_queries": int}`.
- `BGEM3DomainTrainer.compare(eval_pairs, corpus_docs, baseline_retriever_fn, finetuned_retriever_fn, top_k=5) -> Dict[str, Any]`
  - Returns `{"baseline": {...}, "finetuned": {...}, "delta": {"recall_at_k": float, "mrr": float}}`.
- `scripts/finetune_bgem3.py`:
  - `build-dataset --corpus <json> --golden <json> --output <jsonl> [--num-negatives 2]`
  - `train --triplets <jsonl> --output-dir <dir> [--epochs 2] [--batch-size 8] [--dry-run]`
  - `eval --golden <json> --corpus <json> [--model-dir <dir>] [--top-k 5]`

## 4. Security & Governance
- **Positive Inclusion Rule**: Only chunks with `status == "INDEXED"` (`Status.INDEXED.value`) and `sensitivity in {"public", "internal"}` (`_LLM_SAFE_SENSITIVITIES`) are eligible for `pos` or `neg` triplets; PII/secret filtering is enforced upstream by `preprocess/governance/kb_governance.py`.
- **Artifact Retention**: Generated JSONL triplets and `training_manifest.json` are local training artifacts and are not committed to git.
