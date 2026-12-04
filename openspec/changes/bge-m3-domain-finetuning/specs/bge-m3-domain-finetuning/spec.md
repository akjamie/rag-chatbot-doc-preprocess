# Spec: bge-m3-domain-finetuning

## Purpose
Provide an offline-safe BGE-M3 domain fine-tuning pipeline featuring deterministic lexical hard-negative triplet mining (with optional injected similarity), strict `INDEXED` + `public`/`internal` governance inclusion, reproducible `MultipleNegativesRankingLoss` / `dry_run` training manifests, baseline-vs-fine-tuned retrieval comparison (`Recall@k`, `MRR`), and CLI subcommands.

## ADDED Requirements

### Requirement: Hard-Negative Triplet Mining with Governance Filtering
`BGEM3FineTuneDatasetBuilder` SHALL mine `(query, pos, neg)` triplets from corpus chunks and golden pairs (`{"query", "expected_doc_ids"}`) using deterministic lexical similarity by default (or an injected `similarity_fn`), enforcing positive inclusion of only `status == "INDEXED"` (`Status.INDEXED.value`) and `sensitivity in {"public", "internal"}` (`_LLM_SAFE_SENSITIVITIES`) chunks and handling missing/insufficient candidates cleanly.

#### Scenario: Mine hard negatives with lexical hardness and strict governance inclusion
- **GIVEN** a corpus containing `INDEXED` (`public`/`internal`), `QUARANTINED`, `ARCHIVED`, `PENDING`, and `restricted` chunks plus golden pairs
- **WHEN** `build_triplets(corpus_docs, golden_pairs, num_negatives=2)` is called offline without `similarity_fn`
- **THEN** only `INDEXED` chunks with `sensitivity in {"public", "internal"}` SHALL appear in `pos` or `neg`, no external model weights SHALL be downloaded, and `neg` SHALL rank non-positive candidates by descending lexical similarity to `query`.

#### Scenario: Handle missing positives and fewer-than-k eligible negatives
- **GIVEN** a golden pair whose expected positive doc is missing or `QUARANTINED`, and another golden pair where only 1 eligible negative exists for `num_negatives=2`
- **WHEN** `build_triplets` executes
- **THEN** the pair with no eligible positive SHALL be skipped, and the pair with 1 eligible negative SHALL emit a triplet with `len(neg) == 1`.

**Acceptance criteria**
- [ ] AC1: `BGEM3FineTuneDatasetBuilder` defaults to offline lexical similarity, ranks hard negatives above random non-matching chunks, and strictly admits only `status == "INDEXED"` and `sensitivity in {"public", "internal"}` (test: tests/test_bge_m3_finetuning.py)
- [ ] AC2: `BGEM3FineTuneDatasetBuilder` skips pairs with missing/ineligible positives or zero negatives and caps `neg` to available eligible candidates when `< num_negatives` (test: tests/test_bge_m3_finetuning.py)

### Requirement: Reproducible Fine-Tuning Runner and Baseline-vs-Tuned Evaluator
`BGEM3DomainTrainer` SHALL support `train(triplets_path, output_dir, epochs=2, batch_size=8, dry_run=False)` (using `MultipleNegativesRankingLoss` when `dry_run=False`, or validating JSONL and writing `training_manifest.json` with `"loss": None` when `dry_run=True`), `evaluate(eval_pairs, corpus_docs, retriever_fn, top_k=5)` reporting `recall_at_k` and `mrr`, and `compare(eval_pairs, corpus_docs, baseline_retriever_fn, finetuned_retriever_fn, top_k=5)` returning `{"baseline", "finetuned", "delta"}`.

#### Scenario: Dry-run training produces valid manifest without GPU
- **GIVEN** a valid JSONL triplets file at `triplets_path`
- **WHEN** `BGEM3DomainTrainer.train(triplets_path, output_dir, dry_run=True)` is executed
- **THEN** it SHALL validate the JSONL triplets, write `training_manifest.json` (`"loss": null`) in `output_dir`, and return `{"status": "dry_run_ok", "triplet_count": N}` without downloading model weights.

#### Scenario: Compare evaluates baseline vs fine-tuned retrieval metrics
- **GIVEN** `eval_pairs`, `corpus_docs`, `baseline_retriever_fn`, and `finetuned_retriever_fn`
- **WHEN** `BGEM3DomainTrainer.compare(eval_pairs, corpus_docs, baseline_retriever_fn, finetuned_retriever_fn, top_k=5)` is called
- **THEN** it SHALL return `{"baseline": {"recall_at_k", "mrr", "evaluated_queries"}, "finetuned": {"recall_at_k", "mrr", "evaluated_queries"}, "delta": {"recall_at_k", "mrr"}}`.

**Acceptance criteria**
- [ ] AC3: `BGEM3DomainTrainer.train(..., dry_run=True)` validates triplets and writes `training_manifest.json` (`loss=None`) without downloading weights (test: tests/test_bge_m3_finetuning.py)
- [ ] AC4: `BGEM3DomainTrainer.evaluate(...)` and `BGEM3DomainTrainer.compare(...)` compute `recall_at_k`, `mrr`, and `delta` comparing baseline vs fine-tuned retrievers on the same golden pairs (test: tests/test_bge_m3_finetuning.py)

### Requirement: Fine-Tuning CLI (`scripts/finetune_bgem3.py`)
`scripts/finetune_bgem3.py` SHALL expose `build-dataset`, `train`, and `eval` subcommands (where `eval` constructs the baseline lexical retriever when `--model-dir` is omitted, or compares baseline vs `--model-dir` when provided), returning exit code `0` on success and `1` on missing files/dirs or empty datasets.

#### Scenario: CLI build-dataset writes triplets and fails non-zero on missing/empty inputs
- **GIVEN** valid or missing/empty `--corpus` and `--golden` JSON files
- **WHEN** `finetune_bgem3.py build-dataset` is invoked
- **THEN** valid inputs SHALL exit `0` and write the JSONL triplets file, while missing or empty inputs SHALL exit `1`.

#### Scenario: CLI train and eval subcommands enforce retriever wiring and exit codes
- **GIVEN** valid or missing `--triplets` / `--model-dir` inputs
- **WHEN** `finetune_bgem3.py train --dry-run` or `finetune_bgem3.py eval` (with or without `--model-dir`) is invoked
- **THEN** valid inputs SHALL exit `0` (`eval` returning baseline or baseline-vs-finetuned JSON), while missing files/dirs SHALL exit `1`.

**Acceptance criteria**
- [ ] AC5: `scripts/finetune_bgem3.py build-dataset` writes JSONL triplets on valid inputs (`0`) and exits `1` on missing/empty inputs (test: tests/test_bge_m3_finetuning.py)
- [ ] AC6: `scripts/finetune_bgem3.py train --dry-run` writes `training_manifest.json` (`0`) and exits `1` on missing triplets (test: tests/test_bge_m3_finetuning.py)
- [ ] AC7: `scripts/finetune_bgem3.py eval` runs baseline when `--model-dir` is omitted, runs `compare(...)` when `--model-dir` is provided, and exits `1` on missing `--model-dir` or `--golden` (test: tests/test_bge_m3_finetuning.py)

## Test Strategy
- Unit and CLI tests in `tests/test_bge_m3_finetuning.py` running deterministically offline without downloading HuggingFace weights or requiring a GPU.
- Covers lexical hard-negative ranking, positive `INDEXED` + `public`/`internal` governance inclusion, edge cases (missing positive / `< num_negatives`), `dry_run=True` manifest (`loss=None`), `evaluate()` / `compare()` baseline-vs-tuned metrics, and all 3 CLI subcommands (`build-dataset`, `train`, `eval`).
