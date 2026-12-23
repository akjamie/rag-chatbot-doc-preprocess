"""HTTP client adapters for official HuggingFace Text Embeddings Inference (TEI).

Allows rag-chatbot-doc-preprocess to share the exact same TEI BGE-M3 container as
rag-chatbot via EMBEDDING_SERVICE_URL / RERANK_SERVICE_URL, avoiding duplicate
memory usage and guaranteeing query/index embedding coordinate alignment.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import httpx


def _default_timeout() -> float:
    raw = os.getenv("INFERENCE_SERVICE_TIMEOUT_SECONDS", "60")
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 60.0


class RemoteEmbeddingClient:
    """LangChain-compatible Embeddings client backed by TEI POST /embed."""

    def __init__(
        self,
        base_url: str,
        model_name: str = "BAAI/bge-m3",
        timeout: Optional[float] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout if timeout is not None else _default_timeout()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embed"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json={"inputs": list(texts), "normalize": True})
            resp.raise_for_status()
            payload = resp.json()
        if not isinstance(payload, list) or len(payload) != len(texts):
            raise ValueError(
                f"Invalid TEI /embed response from {url}: expected {len(texts)} vectors"
            )
        return payload

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


class RemoteRerankerClient:
    """Reranker backend backed by TEI POST /rerank (reordered to input index)."""

    def __init__(
        self,
        base_url: str,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        timeout: Optional[float] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout if timeout is not None else _default_timeout()

    def compute_score(
        self,
        pairs: Sequence[Tuple[str, str]],
        normalize: bool = True,
    ) -> List[float]:
        del normalize  # TEI /rerank returns sigmoid-normalized scores by default
        if not pairs:
            return []
        query = pairs[0][0]
        texts = [doc for _, doc in pairs]
        url = f"{self.base_url}/rerank"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                url,
                json={"query": query, "texts": texts, "truncate": True},
            )
            resp.raise_for_status()
            payload = resp.json()
        if not isinstance(payload, list) or len(payload) != len(texts):
            raise ValueError(
                f"Invalid TEI /rerank response from {url}: expected {len(texts)} scores"
            )
        ordered = [0.0] * len(texts)
        for item in payload:
            idx = int(item["index"])
            if 0 <= idx < len(texts):
                ordered[idx] = float(item["score"])
        return ordered
