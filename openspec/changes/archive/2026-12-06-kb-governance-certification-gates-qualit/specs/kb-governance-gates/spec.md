# Delta Spec: KB Governance Gates

## Purpose
Enforce certification gates, content quality gates (`QUARANTINED` status), and 30/60/90-day freshness tiers during document ingestion so uncertified Tier-1 documents, garbled text, and PII leaks are blocked before vector indexing.

## ADDED Requirements

### Requirement: Quality and Tier-1 Certification Gate
`evaluate_quality_gate` SHALL quarantine (`QUARANTINED`) empty/garbled/PII-containing documents or Tier-1 documents missing `owner` or `sensitivity`.

#### Scenario: Tier-1 document missing owner is quarantined
- **GIVEN** a document with `tier=1` and missing `owner`
- **WHEN** `evaluate_quality_gate` runs
- **THEN** it returns `passed=False`, `status="QUARANTINED"`, and a descriptive reason

#### Scenario: Document with PII or garbled content is quarantined
- **GIVEN** a chunk containing a PII pattern or replacement-character corruption
- **WHEN** `evaluate_quality_gate` runs
- **THEN** it returns `passed=False` and `status="QUARANTINED"`

**Acceptance criteria**
- [ ] AC1: `evaluate_quality_gate` quarantines Tier-1 docs missing `owner`/`sensitivity` and blocks vector indexing in `DocEmbeddingJob` (test: tests/test_kb_governance_gates.py)
- [ ] AC2: `evaluate_quality_gate` quarantines empty, garbled, or PII-containing chunks (test: tests/test_kb_governance_gates.py)

### Requirement: Freshness Tiers (30/60/90d) and Schema Migration
`compute_freshness_expiry` SHALL compute 30d (Tier 1), 60d (Tier 2), and 90d (Tier 3) expiry dates, and `ensure_index_logs_schema` SHALL idempotently migrate governance columns on existing `index_logs` tables.

#### Scenario: Freshness expiry and legacy schema migration
- **GIVEN** `tier=1`, `tier=2`, `tier=3` and a legacy `index_logs` SQLite/PG table
- **WHEN** `compute_freshness_expiry` and `ensure_index_logs_schema` execute
- **THEN** expiries are 30/60/90 days respectively and all governance columns exist on `index_logs`

**Acceptance criteria**
- [ ] AC3: `compute_freshness_expiry` enforces 30/60/90d tiers and `ensure_index_logs_schema` idempotently adds governance columns (test: tests/test_kb_governance_gates.py)

## Test Strategy
Unit tests in `tests/test_kb_governance_gates.py` will verify:
1. Tier-1 missing `owner`/`sensitivity` quarantine and `DocEmbeddingJob._process_document` skipping vector upsert.
2. Garbled text and PII detection quarantine.
3. 30/60/90d freshness expiry calculation and idempotent `ensure_index_logs_schema` migration.
