"""Tests for Phase 4: BGE-M3 domain fine-tuning pipeline (hard-negative mining, trainer, compare, CLI)."""

import json
from pathlib import Path

from langchain_core.documents import Document

from preprocess.finetuning.bge_m3_trainer import BGEM3DomainTrainer, BGEM3FineTuneDatasetBuilder


def _sample_corpus():
    return [
        Document(
            page_content="Qdrant RRF fusion combines dense and sparse Prefetch vectors for hybrid search.",
            metadata={"doc_id": "d_pos", "status": "INDEXED", "sensitivity": "internal"},
        ),
        Document(
            page_content="Qdrant sparse Prefetch configuration requires lexical weights from BGE-M3.",
            metadata={"doc_id": "d_hard_neg", "status": "INDEXED", "sensitivity": "public"},
        ),
        Document(
            page_content="Cafeteria lunch menu features pasta on Fridays.",
            metadata={"doc_id": "d_easy_neg", "status": "INDEXED", "sensitivity": "public"},
        ),
        Document(
            page_content="Qdrant RRF quarantined draft.",
            metadata={"doc_id": "d_quarantined", "status": "QUARANTINED", "sensitivity": "public"},
        ),
        Document(
            page_content="Qdrant RRF archived old doc.",
            metadata={"doc_id": "d_archived", "status": "ARCHIVED", "sensitivity": "public"},
        ),
        Document(
            page_content="Qdrant RRF pending doc.",
            metadata={"doc_id": "d_pending", "status": "PENDING", "sensitivity": "public"},
        ),
        Document(
            page_content="Qdrant RRF restricted executive doc.",
            metadata={"doc_id": "d_restricted", "status": "INDEXED", "sensitivity": "restricted"},
        ),
        Document(
            page_content="Qdrant RRF missing sensitivity doc.",
            metadata={"doc_id": "d_no_sens", "status": "INDEXED"},
        ),
    ]


def test_hard_negative_mining_governance_inclusion_and_edge_cases():
    """AC1 & AC2: Offline lexical hard-negative ranking, strict INDEXED+{public,internal} inclusion, and edge cases."""
    corpus = _sample_corpus()
    golden = [
        {"query": "How does Qdrant RRF fusion use sparse Prefetch vectors?", "expected_doc_ids": ["d_pos"], "tier": 1},
        {"query": "Missing positive doc", "expected_doc_ids": ["d_missing"]},
        {"query": "Quarantined positive doc", "expected_doc_ids": ["d_quarantined"]},
    ]
    builder = BGEM3FineTuneDatasetBuilder()
    triplets = builder.build_triplets(corpus, golden, num_negatives=2)

    # Missing/quarantined positive pairs are skipped; only valid pair remains
    assert len(triplets) == 1
    t = triplets[0]
    assert "Qdrant RRF fusion" in t["pos"]
    assert len(t["neg"]) == 2
    # Hard negative (Qdrant sparse Prefetch...) must rank above easy negative (Cafeteria lunch menu...)
    assert "Prefetch" in t["neg"][0]
    for neg_text in t["neg"]:
        assert "quarantined" not in neg_text.lower()
        assert "archived" not in neg_text.lower()
        assert "pending" not in neg_text.lower()
        assert "restricted" not in neg_text.lower()
        assert "missing sensitivity" not in neg_text.lower()

    # Fewer than num_negatives available -> caps cleanly
    small_corpus = corpus[:2]  # only d_pos and d_hard_neg
    capped = builder.build_triplets(small_corpus, golden[:1], num_negatives=3)
    assert len(capped) == 1
    assert len(capped[0]["neg"]) == 1

    # Zero eligible negatives -> skipped
    no_neg = builder.build_triplets(corpus[:1], golden[:1], num_negatives=2)
    assert no_neg == []


def test_trainer_dry_run_manifest_and_compare_metrics(tmp_path: Path):
    """AC3 & AC4: dry_run=True manifest (loss=None) and evaluate/compare (delta = finetuned - baseline)."""
    triplets_path = tmp_path / "triplets.jsonl"
    triplets_path.write_text(
        json.dumps({"query": "q1", "pos": "pos1", "neg": ["neg1"]}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "model_out"
    trainer = BGEM3DomainTrainer(model_name="BAAI/bge-m3")
    res = trainer.train(str(triplets_path), str(out_dir), epochs=1, batch_size=4, dry_run=True)

    assert res["status"] == "dry_run_ok"
    assert res["triplet_count"] == 1
    manifest_path = out_dir / "training_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["loss"] is None
    assert manifest["loss_fn"] is None

    corpus = _sample_corpus()[:3]
    eval_pairs = [{"query": "Qdrant RRF", "expected_doc_ids": ["d_pos"]}]

    def _baseline(_q, _docs, _k):
        return [corpus[1], corpus[0]]  # d_pos at rank 2 -> MRR 0.5

    def _finetuned(_q, _docs, _k):
        return [corpus[0], corpus[1]]  # d_pos at rank 1 -> MRR 1.0

    cmp = trainer.compare(eval_pairs, corpus, _baseline, _finetuned, top_k=2)
    assert cmp["baseline"]["mrr"] == 0.5
    assert cmp["finetuned"]["mrr"] == 1.0
    assert cmp["delta"]["mrr"] == 0.5


def test_finetune_bgem3_cli_build_train_eval_and_exit_codes(tmp_path: Path, capsys):
    """AC5, AC6, AC7: CLI subcommands build-dataset, train --dry-run, eval (with/without --model-dir), and exit 1 on errors."""
    from scripts import finetune_bgem3

    corpus_file = tmp_path / "corpus.json"
    golden_file = tmp_path / "golden.json"
    triplets_file = tmp_path / "triplets.jsonl"
    model_dir = tmp_path / "model_dir"

    corpus_payload = [
        {"page_content": d.page_content, **d.metadata}
        for d in _sample_corpus()[:3]
    ]
    golden_payload = [
        {"query": "How does Qdrant RRF fusion use sparse Prefetch vectors?", "expected_doc_ids": ["d_pos"]}
    ]
    corpus_file.write_text(json.dumps(corpus_payload), encoding="utf-8")
    golden_file.write_text(json.dumps(golden_payload), encoding="utf-8")

    # AC5: build-dataset
    assert finetune_bgem3.main(["build-dataset", "--corpus", str(corpus_file), "--golden", str(golden_file), "--output", str(triplets_file)]) == 0
    assert triplets_file.exists()
    assert finetune_bgem3.main(["build-dataset", "--corpus", str(tmp_path / "missing.json"), "--golden", str(golden_file), "--output", str(triplets_file)]) == 1

    empty_golden = tmp_path / "empty_golden.json"
    empty_golden.write_text("[]", encoding="utf-8")
    assert finetune_bgem3.main(["build-dataset", "--corpus", str(corpus_file), "--golden", str(empty_golden), "--output", str(triplets_file)]) == 1

    # AC6: train --dry-run
    assert finetune_bgem3.main(["train", "--triplets", str(triplets_file), "--output-dir", str(model_dir), "--dry-run"]) == 0
    assert (model_dir / "training_manifest.json").exists()
    assert finetune_bgem3.main(["train", "--triplets", str(tmp_path / "missing.jsonl"), "--output-dir", str(model_dir), "--dry-run"]) == 1

    # AC7: eval without --model-dir (baseline only) and with --model-dir (dry-run illustrative compare)
    capsys.readouterr()
    assert finetune_bgem3.main(["eval", "--golden", str(golden_file), "--corpus", str(corpus_file), "--top-k", "2"]) == 0
    base_out = json.loads(capsys.readouterr().out)
    assert "baseline" in base_out

    assert finetune_bgem3.main(["eval", "--golden", str(golden_file), "--corpus", str(corpus_file), "--model-dir", str(model_dir), "--top-k", "2"]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["evaluation_mode"] == "dry_run_illustrative"
    assert "baseline" in cmp_out and "finetuned" in cmp_out and "delta" in cmp_out

    assert finetune_bgem3.main(["eval", "--golden", str(golden_file), "--corpus", str(corpus_file), "--model-dir", str(tmp_path / "missing_dir")]) == 1


def test_trainer_non_dry_run_uses_all_hard_negatives(tmp_path: Path, monkeypatch):
    """R1-#3 & Advisory #4: Non-dry-run expands all mined hard negatives into InputExample and invokes fit/save."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    triplets_path = tmp_path / "triplets.jsonl"
    triplets_path.write_text(
        json.dumps({"query": "q1", "pos": "pos1", "neg": ["neg1", "neg2"]}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "trained_out"

    captured = {}

    class FakeInputExample:
        def __init__(self, texts):
            self.texts = texts

    fake_model = MagicMock()

    def _fake_fit(train_objectives, epochs, show_progress_bar):
        loader, _loss = train_objectives[0]
        captured["examples"] = list(loader.dataset)

    fake_model.fit.side_effect = _fake_fit
    fake_st = SimpleNamespace(
        InputExample=FakeInputExample,
        SentenceTransformer=MagicMock(return_value=fake_model),
        losses=SimpleNamespace(MultipleNegativesRankingLoss=MagicMock(return_value="mnrl")),
    )
    fake_torch_data = SimpleNamespace(DataLoader=lambda ds, shuffle, batch_size: SimpleNamespace(dataset=ds))
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(utils=SimpleNamespace(data=fake_torch_data)))
    monkeypatch.setitem(sys.modules, "torch.utils", SimpleNamespace(data=fake_torch_data))
    monkeypatch.setitem(sys.modules, "torch.utils.data", fake_torch_data)

    trainer = BGEM3DomainTrainer(model_name="BAAI/bge-m3")
    res = trainer.train(str(triplets_path), str(out_dir), epochs=1, batch_size=2, dry_run=False)
    assert res["status"] == "trained"
    assert res["loss_fn"] == "MultipleNegativesRankingLoss"
    assert len(captured["examples"]) == 2
    assert captured["examples"][0].texts == ["q1", "pos1", "neg1"]
    assert captured["examples"][1].texts == ["q1", "pos1", "neg2"]
    fake_model.save.assert_called_once_with(str(out_dir))
