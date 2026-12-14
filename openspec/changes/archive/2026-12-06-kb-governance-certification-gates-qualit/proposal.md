# Proposal: KB Governance Certification Gates, Quality Gate, and Freshness Tiers

## Why
Enterprise KB ingestion currently indexes any non-empty document without checking Tier-1 stewardship (`owner`, `sensitivity`), content quality (garbled text / PII leaks), or certification freshness (30/60/90d expiry and `supersedes` lifecycle).

## What Changes
- **KB Governance Engine (`preprocess/governance/kb_governance.py`)**: Implement `evaluate_quality_gate` (quarantining empty/garbled/PII/unowned Tier-1 docs), `compute_freshness_expiry` (30d/60d/90d), and `is_certification_expired`.
- **IndexLog Governance Schema (`preprocess/index_log/__init__.py`, `preprocess/index_log/repositories.py`)**: Add `QUARANTINED`/`INDEXED`/`ARCHIVED`/`SUPERSEDED` statuses and nullable governance columns (`owner`, `sensitivity`, `tier`, `certified_by`, `certified_date`, `certification_expiry`, `supersedes`, `acl_groups`) with idempotent `ensure_index_logs_schema` migration.
- **Job Integration (`preprocess/doc_embedding_job.py`)**: Enforce quality & certification gates before vector indexing and propagate governance metadata (`owner`, `sensitivity`, `tier`, `acl_groups`, `status`) onto indexed chunks.

## Impact
- Prevents uncertified Tier-1 docs, garbled text, and PII leaks from entering Qdrant.
- Propagates `acl_groups`, `tier`, `sensitivity`, and `status` metadata required by `rag-chatbot` pre-filtering.
