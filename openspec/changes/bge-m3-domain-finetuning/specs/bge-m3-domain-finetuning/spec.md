# Spec: bge-m3-domain-finetuning

## Purpose
Provide an offline-safe BGE-M3 domain fine-tuning pipeline featuring hard-negative triplet mining with governance filtering, reproducible dry-run and GPU training manifests, and retrieval evaluation (`Recall@k`, `MRR`).

## ADDED Requirements

### Requirement: Hard-Negative Triplet Mining with Governance Filtering
`BGEM3FineTuneDatasetBuilder` SHALL mine `(query, positive, hard_negatives)` triplets from corpus chunks and golden query-document pairs while excluding `QUARANTINED` or non-indexable chunks.

#### Scenario: Mine hard negatives while excluding quarantined chunks
- **GIVEN** a corpus containing `INDEXED` chunks and `QUARANTINED` or restricted chunks
- **WHEN** `build_triplets(corpus_docs, golden_pairs, num_negatives=2)` is called
- **THEN** every returned triplet SHALL contain non-empty `query`, `pos`, and `neg` fields, no `QUARANTINED` chunk SHALL appear in `pos` or `neg`, and `neg` SHALL exclude the ground-truth positive document.

**Acceptance criteria**
- [ ] AC1: `BGEM3FineTuneDatasetBuilder` mines hard negatives and excludes `QUARANTINED` and restricted documents (test: tests/test_bge_m3_finetuning.py)

### Requirement: Reproducible Fine-Tuning Runner and Dry-Run Manifest
`BGEM3DomainTrainer` SHALL support `train(triplets_path, output_dir, dry_run=False)` producing a JSON training manifest with dataset size, model name, hyperparameters, and output artifact path, and SHALL support `evaluate(eval_pairs, corpus_docs, retriever_fn)` reporting `recall_at_k` and `mrr`.

#### Scenario: Dry-run training produces valid manifest without GPU
- **GIVEN** a valid JSONL triplets file at `triplets_path`
- **WHEN** `BGEM3DomainTrainer.train(triplets_path, output_dir, dry_run=True)` is executed
- **THEN** it SHALL validate the JSONL triplets, write `training_manifest.json` in `output_dir`, and return `{"status": "dry_run_ok", "triplet_count": N}` without downloading model weights.

**Acceptance criteria**
- [ ] AC2: `BGEM3DomainTrainer` writes `training_manifest.json` in `dry_run=True` mode and computes `Recall@k` / `MRR` metrics in `evaluate` (test: tests/test_bge_m3_finetuning.py)

### Requirement: Fine-Tuning CLI (`scripts/finetune_bgem3.py`)
`scripts/finetune_bgem3.py` SHALL expose `build-dataset`, `train`, and `eval` subcommands returning exit code `0` on success and non-zero on missing inputs or empty datasets.

#### Scenario: CLI returns non-zero on missing triplets file
- **GIVEN** a missing triplets path `missing.jsonl`
- **WHEN** `finetune_bgem3.py train --triplets missing.jsonl --output-dir out --dry-run` is invoked
- **THEN** it SHALL exit with code `1`.

**Acceptance criteria**
- [ ] AC3: `scripts/finetune_bgem3.py` supports `build-dataset`, `train`, and `eval` with proper exit codes (test: tests/test_bge_m3_finetuning.py)

## Test Strategy
- Unit and CLI tests in `tests/test_bge_m3_finetuning.py` running deterministically offline without downloading HuggingFace weights or requiring a GPU.
- Verify hard-negative mining, `QUARANTINED`/restricted exclusion, `dry_run=True` manifest generation, `evaluate` metrics, and CLI exit codes.
