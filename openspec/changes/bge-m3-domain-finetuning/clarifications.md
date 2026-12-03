# Clarifications: bge-m3-domain-finetuning

> Requirement: "Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"
> Mode: no-grill (self-settled + Round 1 Spec Review resolutions)

## Requirement
"Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"

## Settled decisions
1. **Offline Lexical Default vs Optional Embedding Similarity**: `BGEM3FineTuneDatasetBuilder.build_triplets(corpus_docs, golden_pairs, num_negatives=2, similarity_fn=None)` defaults to deterministic offline lexical token-overlap/BM25-style similarity when `similarity_fn` is `None` (zero HuggingFace weight downloads in CI). Optional dense embedding similarity is only used when `similarity_fn` is explicitly injected (e.g. under `--execute`/GPU runs).
2. **Positive Inclusion Governance & Privacy Rule**: Mirroring `build_qdrant_acl_filter` and `Status` in `preprocess/index_log/__init__.py`, `BGEM3FineTuneDatasetBuilder` MUST enforce a positive inclusion rule: only chunks with `metadata.get("status") == "INDEXED"` (`Status.INDEXED.value`) AND `metadata.get("sensitivity") in {"public", "internal"}` are eligible for `pos` or `neg`. This excludes `PENDING`, `IN_PROGRESS`, `FAILED`, `COMPLETED`, `QUARANTINED`, `ARCHIVED`, `SUPERSEDED`, missing `status`, missing `sensitivity`, and `restricted`/`confidential`/`secret` chunks. Generated JSONL triplets and `training_manifest.json` are local-only artifacts (never committed to git or uploaded externally).
3. **Golden-Pair Schema & Edge Cases**: Each golden pair uses `{"query": str, "expected_doc_ids": List[str], "tier": Optional[int], "sensitivity": Optional[str]}` (matching `eval/golden_set.json`). Edge cases: (a) if a golden pair's positive doc is missing from `corpus_docs`, non-`INDEXED`, or disallowed sensitivity, skip that pair; (b) if fewer than `num_negatives` eligible non-positive chunks exist, emit all available eligible negatives; (c) if 0 eligible negatives exist, skip that pair.
4. **Pinned Training Loss & Method**: `BGEM3DomainTrainer.train` uses `MultipleNegativesRankingLoss` (InfoNCE) via `sentence_transformers` when `dry_run=False`, and validates JSONL triplets + writes `training_manifest.json` when `dry_run=True` without downloading weights.
5. **CLI Contracts**:
   - `build-dataset --corpus <json> --golden <json> --output <jsonl> [--num-negatives 2]`
   - `train --triplets <jsonl> --output-dir <dir> [--epochs 2] [--batch-size 8] [--dry-run]`
   - `eval --golden <json> --corpus <json> [--model-dir <dir>] [--top-k 5]`
   All subcommands exit `0` on success and `1` on missing input files or empty datasets.
6. **Governance Level**: L2 (spec-first) is retained because the change adds production modules (`preprocess/finetuning/bge_m3_trainer.py`, `scripts/finetune_bgem3.py`) and updates `.github/workflows/ci.yml`.

## Open questions
(none)
