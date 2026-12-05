"""CLI entrypoint for BGE-M3 domain fine-tuning: build-dataset, train, and eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_core.documents import Document

from preprocess.finetuning.bge_m3_trainer import (
    BGEM3DomainTrainer,
    BGEM3FineTuneDatasetBuilder,
    lexical_retriever,
)


def _load_corpus(path_str: str) -> List[Document]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path_str}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Corpus JSON must be a non-empty list.")
    docs: List[Document] = []
    for entry in raw:
        content = str(entry.get("page_content") or "")
        meta = {k: v for k, v in entry.items() if k != "page_content"}
        docs.append(Document(page_content=content, metadata=meta))
    return docs


def _load_golden(path_str: str) -> List[Dict[str, Any]]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Golden file not found: {path_str}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Golden JSON must be a non-empty list.")
    return raw


def _build_model_retriever(model_dir: Path) -> tuple[Callable[[str, List[Document], int], List[Document]], str]:
    manifest_path = model_dir / "training_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "dry_run_ok":
            return lexical_retriever, "dry_run_illustrative"

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_dir))
    cached_vecs: Dict[int, Any] = {}

    def _dense_retriever(query: str, corpus_docs: List[Document], top_k: int) -> List[Document]:
        key = id(corpus_docs)
        if key not in cached_vecs:
            cached_vecs[key] = model.encode([d.page_content for d in corpus_docs], normalize_embeddings=True)
        d_vecs = cached_vecs[key]
        q_vec = model.encode(query, normalize_embeddings=True)
        scored = sorted(
            zip((d_vecs @ q_vec).tolist(), corpus_docs),
            key=lambda item: item[0],
            reverse=True,
        )
        return [doc for _score, doc in scored[: max(1, int(top_k))]]

    return _dense_retriever, "model_weights"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finetune_bgem3", description="BGE-M3 domain fine-tuning CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-dataset", help="Mine hard-negative triplets from corpus + golden pairs")
    p_build.add_argument("--corpus", required=True)
    p_build.add_argument("--golden", required=True)
    p_build.add_argument("--output", required=True)
    p_build.add_argument("--num-negatives", type=int, default=2)

    p_train = sub.add_parser("train", help="Fine-tune BGE-M3 on triplets JSONL or run dry-run")
    p_train.add_argument("--triplets", required=True)
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--epochs", type=int, default=2)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--model-name", default="BAAI/bge-m3")
    p_train.add_argument("--dry-run", action="store_true")

    p_eval = sub.add_parser("eval", help="Evaluate baseline or baseline vs --model-dir")
    p_eval.add_argument("--golden", required=True)
    p_eval.add_argument("--corpus", required=True)
    p_eval.add_argument("--model-dir", default=None)
    p_eval.add_argument("--top-k", type=int, default=5)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build-dataset":
            corpus_docs = _load_corpus(args.corpus)
            golden_pairs = _load_golden(args.golden)
            builder = BGEM3FineTuneDatasetBuilder()
            triplets = builder.build_triplets(corpus_docs, golden_pairs, num_negatives=args.num_negatives)
            if not triplets:
                raise ValueError("No eligible triplets produced.")
            count = builder.write_jsonl(triplets, args.output)
            print(json.dumps({"status": "ok", "triplet_count": count, "output": args.output}))
            return 0

        if args.command == "train":
            trainer = BGEM3DomainTrainer(model_name=args.model_name)
            res = trainer.train(
                triplets_path=args.triplets,
                output_dir=args.output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                dry_run=args.dry_run,
            )
            print(json.dumps(res))
            return 0

        if args.command == "eval":
            corpus_docs = _load_corpus(args.corpus)
            golden_pairs = _load_golden(args.golden)
            trainer = BGEM3DomainTrainer()
            if not args.model_dir:
                baseline = trainer.evaluate(golden_pairs, corpus_docs, lexical_retriever, top_k=args.top_k)
                print(json.dumps({"evaluation_mode": "baseline_lexical", "baseline": baseline}))
                return 0

            model_dir = Path(args.model_dir)
            if not model_dir.is_dir():
                raise FileNotFoundError(f"Model directory not found: {args.model_dir}")
            tuned_fn, eval_mode = _build_model_retriever(model_dir)
            cmp = trainer.compare(
                golden_pairs,
                corpus_docs,
                baseline_retriever_fn=lexical_retriever,
                finetuned_retriever_fn=tuned_fn,
                top_k=args.top_k,
            )
            cmp["evaluation_mode"] = eval_mode
            print(json.dumps(cmp))
            return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
