# Tasks: kb-governance-certification-gates-qualit

- [x] 1.1 Create `preprocess/governance/kb_governance.py` (`evaluate_quality_gate`, `compute_freshness_expiry`, `is_certification_expired`). (test: tests/test_kb_governance_gates.py)
- [x] 1.2 Update `preprocess/index_log/__init__.py` and `repositories.py` with `QUARANTINED`/`INDEXED`/`ARCHIVED`/`SUPERSEDED` statuses, governance columns, and `ensure_index_logs_schema` migration. (test: tests/test_kb_governance_gates.py)
- [x] 1.3 Wire `evaluate_quality_gate` and governance metadata propagation into `preprocess/doc_embedding_job.py`. (test: tests/test_kb_governance_gates.py)
- [x] 1.4 Add unit tests in `tests/test_kb_governance_gates.py` and run pytest. (test: tests/test_kb_governance_gates.py)
