# Clarifications: bge-m3-domain-finetuning

> Requirement: "Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"
> Mode: no-grill (self-settled + Round 1 & Round 2 Spec Review resolutions)

## Requirement
"Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"

## Settled decisions
1. **Offline Lexical Default vs Optional Embedding Similarity**: `BGEM3FineTuneDatasetBuilder.build_triplets(corpus_docs, golden_pairs, num_negatives=2, similarity_fn=None)` defaults to deterministic offline lexical token-overlap similarity when `similarity_fn` is `None` (zero HuggingFace weight downloads in CI). Optional dense embedding similarity is only used when `similarity_fn` is explicitly injected (e.g. under `--execute`/GPU runs).
2. **Positive Inclusion Governance & PII Rule**: Using the local `Status` enum (`preprocess/index_log/__init__.py`) and `_LLM_SAFE_SENSITIVITIES = {"public", "internal"}` (`preprocess/enrichment/contextual_enricher.py:13`), `BGEM3FineTuneDatasetBuilder` MUST enforce a positive inclusion rule: only chunks with `metadata.get("status") == "INDEXED"` (`Status.INDEXED.value`) AND `metadata.get("sensitivity") in {"public", "internal"}` are eligible for `pos` or `neg`. This excludes `PENDING`, `IN_PROGRESS`, `FAILED`, `COMPLETED`, `QUARANTINED`, `ARCHIVED`, `SUPERSEDED`, missing `status`, missing `sensitivity`, and `restricted`/`confidential`/`secret` chunks. Upstream PII/secret gating is enforced during ingestion by `preprocess/governance/kb_governance.py`. Generated JSONL triplets and `training_manifest.json` are local-only artifacts (never committed to git or uploaded externally).
3. **Inline Golden-Pair Schema & Edge Cases**: Golden-pair files supplied via `--golden <json>` (e.g., exported from `rag-chatbot`) use the inline schema `{"query": str, "expected_doc_ids": List[str], "tier": Optional[int], "sensitivity": Optional[str]}`. Edge cases: (a) if a golden pair's positive doc is missing from `corpus_docs`, non-`INDEXED`, or disallowed sensitivity, skip that pair; (b) if fewer than `num_negatives` eligible non-positive chunks exist, emit all available eligible negatives; (c) if 0 eligible negatives exist, skip that pair.
4. **Pinned Training Loss, Manifest & Baseline-vs-Tuned Comparison**: `BGEM3DomainTrainer.train` uses `MultipleNegativesRankingLoss` (InfoNCE) via `sentence_transformers` when `dry_run=False` (recording `"loss": "MultipleNegativesRankingLoss"` in `training_manifest.json`), and validates JSONL triplets + writes `training_manifest.json` with `"loss": None` when `dry_run=True` without downloading weights. `BGEM3DomainTrainer.compare(eval_pairs, corpus_docs, baseline_retriever_fn, finetuned_retriever_fn, top_k=5)` returns `{"baseline": {...}, "finetuned": {...}, "delta": {"recall_at_k": float, "mrr": float}}`.
5. **CLI Contracts & `eval --model-dir` Retriever Construction**:
   - `build-dataset --corpus <json> --golden <json> --output <jsonl> [--num-negatives 2]`
   - `train --triplets <jsonl> --output-dir <dir> [--epochs 2] [--batch-size 8] [--dry-run]`
   - `eval --golden <json> --corpus <json> [--model-dir <dir>] [--top-k 5]`:
     - When `--model-dir` is omitted: builds an offline lexical baseline `retriever_fn` and outputs `{"baseline": {"recall_at_k", "mrr", "evaluated_queries"}}`.
     - When `--model-dir` is provided: validates `--model-dir` exists (exiting `1` if missing), builds baseline + fine-tuned `retriever_fn`s (`SentenceTransformer(model_dir)` if weights exist, or deterministic offline adapter scoring for dry-run manifest directories), runs `compare(...)`, and outputs `{"baseline": ..., "finetuned": ..., "delta": ...}`.
   All subcommands exit `0` on success and `1` on missing input files/dirs or empty datasets.
6. **Governance Metadata**: `.openspec.yaml` (`changeType: change`) and L2 (spec-first) are appropriate because this change adds production modules (`preprocess/finetuning/bge_m3_trainer.py`, `scripts/finetune_bgem3.py`) and updates `.github/workflows/ci.yml`. Note: the `config/common_settings.py (41 inbound refs)` string in `.openspec.yaml` and `chore` / `v1_intent: L0` in `risk-assessment.yaml` were emitted by the `asdlc new` heuristic seed (`explore.md` reports `CommonConfig` at 48 edges, and no diff modifies `config/common_settings.py`).

## Open questions
(none)
