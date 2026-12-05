"""BGE-M3 domain fine-tuning pipeline: offline lexical hard-negative mining, trainer, and evaluator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from langchain_core.documents import Document

from preprocess.enrichment.contextual_enricher import LLM_SAFE_SENSITIVITIES
from preprocess.index_log import Status

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> Set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def lexical_similarity(query: str, text: str) -> float:
    """Deterministic offline token-overlap similarity in [0.0, 1.0]."""
    q_toks = _tokenize(query)
    d_toks = _tokenize(text)
    if not q_toks or not d_toks:
        return 0.0
    return len(q_toks & d_toks) / max(1, len(q_toks))


def lexical_retriever(query: str, corpus_docs: List[Document], top_k: int = 5) -> List[Document]:
    """Deterministic offline lexical retriever over corpus_docs (filters zero-overlap noise)."""
    scored = [(lexical_similarity(query, d.page_content), d) for d in corpus_docs]
    scored = [item for item in scored if item[0] > 0.0]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _score, doc in scored[: max(1, int(top_k))]]


class BGEM3FineTuneDatasetBuilder:
    """Mines (query, pos, neg) triplets with strict INDEXED + {public, internal} inclusion."""

    @staticmethod
    def is_eligible(doc: Document) -> bool:
        meta = getattr(doc, "metadata", None) or {}
        return (
            meta.get("status") == Status.INDEXED.value
            and meta.get("sensitivity") in LLM_SAFE_SENSITIVITIES
        )

    def build_triplets(
        self,
        corpus_docs: List[Document],
        golden_pairs: List[Dict[str, Any]],
        num_negatives: int = 2,
        similarity_fn: Optional[Callable[[str, str], float]] = None,
    ) -> List[Dict[str, Any]]:
        """Build training triplets using lexical similarity by default (or injected similarity_fn)."""
        sim_fn = similarity_fn or lexical_similarity
        eligible_docs = [doc for doc in corpus_docs if self.is_eligible(doc)]
        doc_by_id: Dict[str, Document] = {}
        for doc in eligible_docs:
            doc_id = str((doc.metadata or {}).get("doc_id") or "")
            if doc_id:
                doc_by_id[doc_id] = doc

        triplets: List[Dict[str, Any]] = []
        for pair in golden_pairs:
            query = str(pair.get("query") or "").strip()
            expected_ids = [str(x) for x in (pair.get("expected_doc_ids") or []) if x]
            if not query or not expected_ids:
                continue

            pos_docs = [doc_by_id[did] for did in expected_ids if did in doc_by_id]
            if not pos_docs:
                continue

            expected_set = set(expected_ids)
            neg_candidates = [
                doc for doc in eligible_docs
                if str((doc.metadata or {}).get("doc_id") or "") not in expected_set
            ]
            if not neg_candidates:
                continue

            scored_negs = sorted(
                neg_candidates,
                key=lambda d: sim_fn(query, d.page_content),
                reverse=True,
            )[: max(1, int(num_negatives))]

            triplets.append(
                {
                    "query": query,
                    "pos": pos_docs[0].page_content,
                    "neg": [d.page_content for d in scored_negs],
                }
            )
        return triplets

    def write_jsonl(self, triplets: List[Dict[str, Any]], output_path: str) -> int:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for row in triplets:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(triplets)


class BGEM3DomainTrainer:
    """Domain fine-tuning runner and baseline-vs-tuned evaluator for BGE-M3."""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name

    @staticmethod
    def _load_triplets(triplets_path: str) -> List[Dict[str, Any]]:
        path = Path(triplets_path)
        if not path.is_file():
            raise FileNotFoundError(f"Triplets file not found: {triplets_path}")
        rows: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if (
                not item.get("query")
                or not item.get("pos")
                or not isinstance(item.get("neg"), list)
                or not item["neg"]
                or not all(isinstance(n, str) and n for n in item["neg"])
            ):
                raise ValueError("Each triplet must contain non-empty query, pos, and non-empty list[str] neg.")
            rows.append(item)
        if not rows:
            raise ValueError("Triplets file is empty.")
        return rows

    def train(
        self,
        triplets_path: str,
        output_dir: str,
        epochs: int = 2,
        batch_size: int = 8,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Train with MultipleNegativesRankingLoss or write dry-run manifest."""
        rows = self._load_triplets(triplets_path)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if dry_run:
            manifest = {
                "status": "dry_run_ok",
                "model_name": self.model_name,
                "triplet_count": len(rows),
                "epochs": epochs,
                "batch_size": batch_size,
                "loss": None,
                "loss_fn": None,
                "output_dir": str(out_path),
            }
            (out_path / "training_manifest.json").write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )
            return manifest

        try:
            from sentence_transformers import InputExample, SentenceTransformer, losses
            from torch.utils.data import DataLoader
        except ImportError as exc:
            raise RuntimeError(
                "Training dependencies missing; install with `pip install -r requirements-train.txt`."
            ) from exc

        model = SentenceTransformer(self.model_name)
        examples = [
            InputExample(texts=[r["query"], r["pos"], neg])
            for r in rows
            for neg in r["neg"]
        ]
        loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        train_loss = losses.MultipleNegativesRankingLoss(model=model)
        model.fit(train_objectives=[(loader, train_loss)], epochs=epochs, show_progress_bar=False)
        model.save(str(out_path))

        manifest = {
            "status": "trained",
            "model_name": self.model_name,
            "triplet_count": len(rows),
            "epochs": epochs,
            "batch_size": batch_size,
            "loss": "MultipleNegativesRankingLoss",
            "loss_fn": "MultipleNegativesRankingLoss",
            "output_dir": str(out_path),
        }
        (out_path / "training_manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        return manifest

    def evaluate(
        self,
        eval_pairs: List[Dict[str, Any]],
        corpus_docs: List[Document],
        retriever_fn: Callable[[str, List[Document], int], List[Document]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate Recall@top_k and MRR on golden pairs."""
        recalls: List[float] = []
        mrrs: List[float] = []
        for pair in eval_pairs:
            query = str(pair.get("query") or "").strip()
            expected = {str(x) for x in (pair.get("expected_doc_ids") or []) if x}
            if not query or not expected:
                continue
            docs = retriever_fn(query, corpus_docs, top_k)[:top_k]
            got_ids = [str((d.metadata or {}).get("doc_id") or "") for d in docs]
            hits = len(expected & set(got_ids))
            recalls.append(hits / len(expected))
            rr = 0.0
            for rank, doc_id in enumerate(got_ids, start=1):
                if doc_id in expected:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)

        count = len(recalls)
        if count == 0:
            return {"recall_at_k": 0.0, "mrr": 0.0, "evaluated_queries": 0}
        return {
            "recall_at_k": round(sum(recalls) / count, 4),
            "mrr": round(sum(mrrs) / count, 4),
            "evaluated_queries": count,
        }

    def compare(
        self,
        eval_pairs: List[Dict[str, Any]],
        corpus_docs: List[Document],
        baseline_retriever_fn: Callable[[str, List[Document], int], List[Document]],
        finetuned_retriever_fn: Callable[[str, List[Document], int], List[Document]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Compare baseline vs fine-tuned retrieval with delta = finetuned - baseline."""
        base = self.evaluate(eval_pairs, corpus_docs, baseline_retriever_fn, top_k=top_k)
        tuned = self.evaluate(eval_pairs, corpus_docs, finetuned_retriever_fn, top_k=top_k)
        return {
            "baseline": base,
            "finetuned": tuned,
            "delta": {
                "recall_at_k": round(tuned["recall_at_k"] - base["recall_at_k"], 4),
                "mrr": round(tuned["mrr"] - base["mrr"], 4),
            },
        }
