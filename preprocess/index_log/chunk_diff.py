"""Chunk-level content_hash diffing for incremental document re-indexing."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from langchain_core.documents import Document


def compute_chunk_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash for normalized chunk text."""
    normalized = " ".join((text or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_chunk_hashes(raw: Optional[str]) -> Dict[str, str]:
    """Parse stored JSON chunk_hashes string into a {chunk_id: content_hash} dict."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        return {}


@dataclass
class ChunkDiffResult:
    """Result of comparing new chunks against previously indexed chunk hashes."""

    to_add: List[Document] = field(default_factory=list)
    unchanged_ids: List[str] = field(default_factory=list)
    to_delete_ids: List[str] = field(default_factory=list)
    new_hashes: Dict[str, str] = field(default_factory=dict)


def compute_chunk_diff(
    previous_hashes: Dict[str, str],
    new_chunks: List[Document],
) -> ChunkDiffResult:
    """Compare new chunks against previous {chunk_id: content_hash} map.

    Chunks whose content_hash already exists in previous_hashes retain their
    prior chunk_id and are skipped from re-embedding. Removed hashes are marked
    for deletion from the vector store.
    """
    hash_to_prev_ids: Dict[str, Deque[str]] = defaultdict(deque)
    for chunk_id, content_hash in previous_hashes.items():
        hash_to_prev_ids[content_hash].append(chunk_id)

    matched_prev_ids: set[str] = set()
    to_add: List[Document] = []
    unchanged_ids: List[str] = []
    new_hashes: Dict[str, str] = {}

    for chunk in new_chunks:
        content_hash = chunk.metadata.get("content_hash") or compute_chunk_hash(
            chunk.page_content
        )
        chunk.metadata["content_hash"] = content_hash

        candidate_queue = hash_to_prev_ids.get(content_hash)
        prev_id = candidate_queue.popleft() if candidate_queue else None
        if prev_id:
            matched_prev_ids.add(prev_id)
            chunk.metadata["chunk_id"] = prev_id
            chunk.metadata["trunk_id"] = prev_id
            unchanged_ids.append(prev_id)
            new_hashes[prev_id] = content_hash
        else:
            chunk_id = chunk.metadata.get("chunk_id") or chunk.metadata.get("trunk_id")
            if not chunk_id:
                chunk_id = content_hash[:26]
                chunk.metadata["chunk_id"] = chunk_id
                chunk.metadata["trunk_id"] = chunk_id
            to_add.append(chunk)
            new_hashes[chunk_id] = content_hash

    to_delete_ids = [
        chunk_id for chunk_id in previous_hashes if chunk_id not in matched_prev_ids
    ]
    return ChunkDiffResult(
        to_add=to_add,
        unchanged_ids=unchanged_ids,
        to_delete_ids=to_delete_ids,
        new_hashes=new_hashes,
    )
