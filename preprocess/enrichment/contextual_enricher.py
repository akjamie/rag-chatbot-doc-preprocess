"""Index-time Contextual Retrieval prefixing and synthetic Question Gen enrichment."""

from __future__ import annotations

import concurrent.futures
import re
from typing import Any, List, Optional

from langchain_core.documents import Document

from utils.logging_util import logger

LLM_SAFE_SENSITIVITIES = frozenset({"public", "internal"})
_LLM_SAFE_SENSITIVITIES = LLM_SAFE_SENSITIVITIES
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s*")
_ENRICHMENT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2)


class ContextualChunkEnricher:
    """Enriches chunks with contextual prefixes and synthetic searchable questions."""

    def __init__(
        self,
        llm: Optional[Any] = None,
        contextual_enabled: bool = False,
        question_gen_enabled: bool = False,
        timeout_s: float = 10.0,
        max_retries: int = 1,
    ):
        self.llm = llm
        self.contextual_enabled = contextual_enabled
        self.question_gen_enabled = question_gen_enabled
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def _invoke_llm_with_fallback(self, prompt: str) -> Optional[str]:
        if self.llm is None:
            return None
        attempts = max(1, int(self.max_retries) + 1)
        for _ in range(attempts):
            try:
                fut = _ENRICHMENT_EXECUTOR.submit(self.llm.invoke, prompt)
                resp = fut.result(timeout=self.timeout_s)
                content = getattr(resp, "content", resp)
                text = str(content or "").strip()
                if text:
                    return text
            except Exception as exc:
                logger.warning(f"Contextual enrichment LLM call failed, using fallback: {exc}")
        return None

    @staticmethod
    def _deterministic_prefix(chunk: Document) -> str:
        meta = chunk.metadata or {}
        source = meta.get("source") or "document"
        heading = meta.get("heading_path") or ""
        if heading:
            return f"Document: {source} | Section: {heading}"
        return f"Document: {source}"

    @staticmethod
    def _deterministic_questions(chunk: Document) -> List[str]:
        meta = chunk.metadata or {}
        heading = meta.get("heading_path") or ""
        source = meta.get("source") or "this document"
        if heading:
            return [f"What does {heading} in {source} explain?"]
        lines = (chunk.page_content or "").strip().splitlines()
        if not lines:
            return []
        first_line = lines[0][:80]
        return [f"What is covered by '{first_line}'?"]

    def _build_prefix(self, chunk: Document, allow_llm: bool) -> str:
        if allow_llm and self.llm is not None:
            meta = chunk.metadata or {}
            prompt = (
                f"Document: {meta.get('source', 'unknown')}\n"
                f"Section: {meta.get('heading_path', '')}\n"
                f"Chunk:\n{chunk.page_content[:1200]}\n\n"
                "Provide a concise 1-sentence situational context prefix for this chunk."
            )
            llm_text = self._invoke_llm_with_fallback(prompt)
            if llm_text:
                return llm_text
        return self._deterministic_prefix(chunk)

    def _build_questions(self, chunk: Document, allow_llm: bool) -> List[str]:
        if allow_llm and self.llm is not None:
            prompt = (
                f"Chunk:\n{chunk.page_content[:1200]}\n\n"
                "Generate up to 3 concise questions this chunk answers, one per line."
            )
            llm_text = self._invoke_llm_with_fallback(prompt)
            if llm_text:
                qs = [
                    _BULLET_PREFIX_RE.sub("", line).strip()
                    for line in llm_text.splitlines()
                    if line.strip()
                ]
                qs = [q for q in qs if q][:3]
                if qs:
                    return qs
        return self._deterministic_questions(chunk)

    def enrich_chunks(self, chunks: List[Document]) -> List[Document]:
        """Enrich chunks in-place (idempotently) and return them."""
        if not chunks or (not self.contextual_enabled and not self.question_gen_enabled):
            return chunks

        for chunk in chunks:
            meta = chunk.metadata
            # Idempotency: never double-prepend if already enriched
            if "raw_content" in meta or "contextual_prefix" in meta:
                continue

            original_text = chunk.page_content
            meta["raw_content"] = original_text

            # Fail-closed privacy gate: only explicitly safe sensitivities may call external LLM
            sensitivity = str(meta.get("sensitivity") or "").lower()
            allow_llm = sensitivity in _LLM_SAFE_SENSITIVITIES

            sections: List[str] = []
            if self.contextual_enabled:
                prefix = self._build_prefix(chunk, allow_llm=allow_llm)
                meta["contextual_prefix"] = prefix
                sections.append(f"[{prefix}]")

            sections.append(original_text)

            if self.question_gen_enabled:
                questions = self._build_questions(chunk, allow_llm=allow_llm)
                meta["generated_questions"] = questions
                if questions:
                    q_block = "\n".join(f"- {q}" for q in questions)
                    sections.append(f"Questions:\n{q_block}")

            chunk.page_content = "\n\n".join(sections)

        return chunks
