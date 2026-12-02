"""Enterprise KB governance: quality gates, Tier-1 certification, and 30/60/90d freshness tiers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

FRESHNESS_DAYS_BY_TIER = {
    1: 30,  # Legal / Compliance
    2: 60,  # Product / API
    3: 90,  # General Wiki
}

_PII_PATTERNS = (
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN
    re.compile(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


@dataclass
class QualityGateResult:
    passed: bool
    status: str
    reasons: List[str] = field(default_factory=list)


def compute_freshness_expiry(
    tier: int,
    certified_date: Optional[datetime] = None,
) -> datetime:
    """Compute certification_expiry based on freshness tier (30/60/90 days)."""
    base = certified_date or datetime.now(UTC)
    days = FRESHNESS_DAYS_BY_TIER.get(int(tier or 3), 90)
    return base + timedelta(days=days)


def is_certification_expired(
    certification_expiry: Optional[datetime],
    now: Optional[datetime] = None,
) -> bool:
    """Return True if certification_expiry is in the past."""
    if certification_expiry is None:
        return False
    ref = now or datetime.now(UTC)
    if certification_expiry.tzinfo is None and ref.tzinfo is not None:
        ref = ref.replace(tzinfo=None)
    elif certification_expiry.tzinfo is not None and ref.tzinfo is None:
        certification_expiry = certification_expiry.replace(tzinfo=None)
    return certification_expiry < ref


def _is_garbled_text(text: str) -> bool:
    if not text:
        return True
    replacement_chars = text.count("\ufffd")
    if replacement_chars >= 3 or (len(text) > 0 and replacement_chars / len(text) > 0.05):
        return True
    non_printable = sum(1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    return len(text) > 0 and (non_printable / len(text)) > 0.05


def evaluate_quality_gate(
    documents: List[Document],
    governance_meta: Optional[Dict[str, Any]] = None,
) -> QualityGateResult:
    """Validate content quality and Tier-1 certification metadata before vector indexing."""
    meta = governance_meta or {}
    reasons: List[str] = []

    non_empty = [d for d in (documents or []) if (getattr(d, "page_content", "") or "").strip()]
    if not non_empty:
        reasons.append("Document contains no non-empty chunks.")

    for idx, doc in enumerate(non_empty):
        text = doc.page_content
        if _is_garbled_text(text):
            reasons.append(f"Chunk {idx} failed garbled-text check.")
            break
        if any(pat.search(text) for pat in _PII_PATTERNS):
            reasons.append(f"Chunk {idx} triggered PII/secret leak pattern.")
            break

    tier = meta.get("tier")
    if tier is not None and int(tier) == 1:
        if not str(meta.get("owner") or "").strip():
            reasons.append("Tier 1 document requires a named 'owner' steward.")
        if not str(meta.get("sensitivity") or "").strip():
            reasons.append("Tier 1 document requires explicit 'sensitivity' classification.")

    if reasons:
        return QualityGateResult(passed=False, status="QUARANTINED", reasons=reasons)
    return QualityGateResult(passed=True, status="INDEXED", reasons=[])
