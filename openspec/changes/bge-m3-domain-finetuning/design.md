# Technical Design: bge-m3-domain-finetuning

> Requirement: "Phase 4: BGE-M3 domain fine-tuning pipeline with hard-negative mining and retrieval evaluation"

## 1. Context & Background
`rag-chatbot-doc-preprocess` already uses `BGEM3HybridEncoder` (`preprocess/store/hybrid_indexer.py`) and enforces KB governance gates (`QUARANTINED` vs `INDEXED`). This change adds an offline-safe fine-tuning pipeline for domain adaptation.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  CORPUS["Indexed Chunks + Golden Pairs"] --> MINER["BGEM3FineTuneDatasetBuilder"]
  MINER -->|"JSONL (query, pos, neg)"| TRAINER["BGEM3DomainTrainer"]
  TRAINER -->|"dry_run=True or GPU LoRA"| OUT["training_manifest.json / adapter"]
  OUT --> EVAL["BGEM3DomainTrainer.evaluate (Recall@k, MRR)"]
```

## 3. Interface Contracts & Data Models
- `BGEM3FineTuneDatasetBuilder.build_triplets(corpus_docs, golden_pairs, num_negatives=2) -> List[Dict[str, Any]]`
- `BGEM3DomainTrainer.train(triplets_path, output_dir, epochs=2, batch_size=8, dry_run=False) -> Dict[str, Any]`
- `BGEM3DomainTrainer.evaluate(eval_pairs, corpus_docs, retriever_fn, top_k=5) -> Dict[str, float]`
- `scripts/finetune_bgem3.py`: `build-dataset`, `train`, `eval` subcommands.

## 4. Security & Governance
- `BGEM3FineTuneDatasetBuilder` excludes chunks with `status == "QUARANTINED"` or `sensitivity in {"restricted", "confidential"}` from training triplets by default.
