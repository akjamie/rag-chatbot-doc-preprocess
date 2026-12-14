# Design: Phase 3 KB Governance (`kb-governance-certification-gates-qualit`)

## Architecture Overview
1. **Governance Module (`preprocess/governance/kb_governance.py`)**:
   - `FRESHNESS_DAYS_BY_TIER = {1: 30, 2: 60, 3: 90}`
   - `evaluate_quality_gate(documents, metadata) -> QualityGateResult(passed, status, reasons)`:
     - Checks empty `documents`, high ratio of replacement/control characters (`\ufffd`), PII regexes (SSN, raw private keys), and Tier-1 stewardship (`tier == 1` requires non-empty `owner` and `sensitivity`).
     - Returns `status = "QUARANTINED"` with reasons on failure.
   - `compute_freshness_expiry(tier, certified_date) -> datetime`
   - `is_certification_expired(certification_expiry, now=None) -> bool`
2. **Schema & Migration (`preprocess/index_log/__init__.py`, `repositories.py`)**:
   - Extend `Status` with `INDEXED`, `QUARANTINED`, `ARCHIVED`, `SUPERSEDED`.
   - Extend `IndexLog` and `ensure_index_logs_schema` with `owner`, `sensitivity`, `tier`, `certified_by`, `certified_date`, `certification_expiry`, `supersedes`, `acl_groups`.
3. **Ingestion Gate (`preprocess/doc_embedding_job.py`)**:
   - Run `evaluate_quality_gate` before `add_documents_in_batches`; if `QUARANTINED`, set `log.status = Status.QUARANTINED`, record `log.error_message`, and skip vector indexing.
