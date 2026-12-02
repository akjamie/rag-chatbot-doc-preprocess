# Clarifications: kb-governance-certification-gates-qualit

> Requirement: "Add KB governance certification gates, quality gate QUARANTINED status, and freshness tiers 30/60/90d"
> Mode: no-grill (self-settled)

## Requirement
"Add KB governance certification gates, quality gate QUARANTINED status, and freshness tiers 30/60/90d"

## Settled decisions
1. **Quality Gate (`QUARANTINED`)**: Reject/quarantine empty chunks, garbled text (excessive non-printable/replacement characters), obvious PII patterns (e.g., SSN/credit-card/API key patterns), or Tier-1 documents missing required governance metadata (`owner`, `sensitivity`), marking `IndexLog.status = Status.QUARANTINED`.
2. **Freshness Tiers (30/60/90d)**: Compute `certification_expiry` from `certified_date` by tier/domain (`tier=1` or legal/compliance -> 30d; `tier=2` or product/API -> 60d; `tier=3` or general wiki -> 90d), and flag expired documents via `is_certification_expired`.
3. **Supersedes & Statuses**: Add `QUARANTINED`, `INDEXED`, `ARCHIVED`, `SUPERSEDED` to `Status` enum, and add nullable governance columns (`owner`, `sensitivity`, `tier`, `certified_by`, `certified_date`, `certification_expiry`, `supersedes`, `acl_groups`) to `IndexLog` with idempotent `ensure_index_logs_schema` migration.

## Open questions
<!-- (none) -->
