# Proposal: bge-m3-domain-finetuning

## Why
Phase 4 of `rag_architecture_design.md` includes domain fine-tuning of BGE-M3 to improve retrieval precision on enterprise terminology, acronyms, and internal policy structures where zero-shot embeddings underperform.

## What Changes
- **Hard-Negative Mining & Dataset Builder (`preprocess/finetuning/bge_m3_trainer.py`)**: `BGEM3FineTuneDatasetBuilder` constructs JSONL training triplets `(query, pos, neg)` from corpus chunks and golden queries, filtering out `QUARANTINED` or restricted/sensitive chunks by default.
- **Domain Trainer & Evaluator (`BGEM3DomainTrainer`)**: Wraps `sentence_transformers` / `FlagEmbedding` fine-tuning with a deterministic `dry_run` mode, checkpoint manifest output, and baseline vs fine-tuned `Recall@k` / `MRR` comparison.
- **CLI Entrypoint (`scripts/finetune_bgem3.py`)**: `build-dataset`, `train`, and `eval` subcommands for reproducible offline or GPU execution.
- **Tests (`tests/test_bge_m3_finetuning.py`)**: Unit tests for hard-negative mining, governance filtering (`QUARANTINED` exclusion), dry-run training manifest, and retrieval evaluation.

## Impact
- Affected components: `preprocess/finetuning/__init__.py`, `preprocess/finetuning/bge_m3_trainer.py`, `scripts/finetune_bgem3.py`, `tests/test_bge_m3_finetuning.py`, `.github/workflows/ci.yml`.
- Backward compatibility: Additive pipeline; existing `BGEM3HybridEncoder` and `DocEmbeddingJob` remain unchanged.
