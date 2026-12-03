# Tasks: bge-m3-domain-finetuning

- [ ] 1.1 Create `preprocess/finetuning/__init__.py` and `preprocess/finetuning/bge_m3_trainer.py` (`BGEM3FineTuneDatasetBuilder` with offline lexical hard-negative mining + strict `INDEXED`/`public`/`internal` inclusion, and `BGEM3DomainTrainer` with `train(..., dry_run=...)` + `evaluate(...)`). (test: tests/test_bge_m3_finetuning.py)
- [ ] 1.2 Create `scripts/finetune_bgem3.py` CLI (`build-dataset`, `train`, `eval`) with structured validation and exit code `1` on missing files or empty datasets. (test: tests/test_bge_m3_finetuning.py)
- [ ] 1.3 Add unit tests in `tests/test_bge_m3_finetuning.py`, update `.github/workflows/ci.yml`, and run pytest. (test: tests/test_bge_m3_finetuning.py)
