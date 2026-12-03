# Clarifications: bge-m3-domain-finetuning

> Requirement: "Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"
> Mode: no-grill (self-settled)

## Requirement
"Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"

## Settled decisions
1. **Triplet & Hard-Negative Mining (`preprocess/finetuning/bge_m3_trainer.py`)**: Build `BGEM3FineTuneDatasetBuilder` that mines `(query, positive, hard_negatives)` triplets from KB chunks and golden `(query, expected_doc_ids)` pairs using lexical/embedding similarity to select high-scoring non-relevant chunks as hard negatives.
2. **Configurable Fine-Tuning & Evaluation (`BGEM3DomainTrainer`)**: Provide `BGEM3DomainTrainer` supporting InfoNCE / MultipleNegativesRankingLoss training via `sentence_transformers` or `FlagEmbedding` when `--execute` is requested, plus a deterministic `dry_run=True` mode that validates triplets, computes baseline vs domain-adapted MRR/Recall@k, and writes a JSON training manifest + evaluation report without requiring GPU hardware in CI.
3. **CLI Entrypoint (`scripts/finetune_bgem3.py`)**: Expose `build-dataset`, `train`, and `eval` subcommands with non-zero exit codes on invalid inputs.
4. **Offline CI Testability**: All unit tests in `tests/test_bge_m3_finetuning.py` run deterministically offline without downloading HuggingFace weights or requiring a GPU.

## Open questions
(none)
