"""Layout-aware document loader using Docling (TableFormer v2) with metadata extraction."""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, List, Optional

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from utils.logging_util import logger


def is_docling_available() -> bool:
    """Return True if docling.document_converter is importable."""
    try:
        import docling.document_converter  # noqa: F401
        return True
    except ImportError:
        return False


def _extract_docling_items(dl_doc: Any, file_path: str) -> List[Document]:
    """Convert a DoclingDocument into LangChain Documents with layout metadata."""
    docs: List[Document] = []
    heading_stack: List[tuple[int, str]] = []

    iterate_items = getattr(dl_doc, "iterate_items", None)
    if callable(iterate_items):
        for item, level in dl_doc.iterate_items():
            label = str(getattr(item, "label", "") or "").lower()
            text = ""
            if hasattr(item, "export_to_markdown"):
                try:
                    text = item.export_to_markdown(dl_doc)
                except TypeError:
                    text = item.export_to_markdown()
            if not text:
                text = str(getattr(item, "text", "") or "").strip()
            if not text:
                continue

            if any(tag in label for tag in ("heading", "header", "title")):
                lvl = int(level) if isinstance(level, int) else 1
                title = text.strip("# ").strip()
                while heading_stack and heading_stack[-1][0] >= lvl:
                    heading_stack.pop()
                heading_stack.append((lvl, title))

            prov_list = getattr(item, "prov", None) or []
            page_no: Optional[int] = None
            bbox: Optional[Dict[str, Any]] = None
            if prov_list:
                first_prov = prov_list[0]
                page_no = getattr(first_prov, "page_no", None)
                raw_bbox = getattr(first_prov, "bbox", None)
                if raw_bbox is not None:
                    if hasattr(raw_bbox, "model_dump"):
                        bbox = raw_bbox.model_dump()
                    elif hasattr(raw_bbox, "as_tuple"):
                        bbox = {"coords": list(raw_bbox.as_tuple())}
                    elif isinstance(raw_bbox, dict):
                        bbox = raw_bbox

            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "parser": "docling",
                        "heading_path": " > ".join(h for _, h in heading_stack),
                        "page_no": page_no,
                        "bbox": bbox,
                        "content_hash": content_hash,
                    },
                )
            )

    if not docs and hasattr(dl_doc, "export_to_markdown"):
        markdown_text = dl_doc.export_to_markdown()
        if markdown_text and markdown_text.strip():
            docs.append(
                Document(
                    page_content=markdown_text,
                    metadata={
                        "source": file_path,
                        "parser": "docling",
                        "heading_path": "",
                        "page_no": 1,
                        "bbox": None,
                        "content_hash": hashlib.sha256(
                            markdown_text.encode("utf-8")
                        ).hexdigest(),
                    },
                )
            )
    return docs


class DoclingBaseLoader(BaseLoader):
    """LangChain BaseLoader adapter over Docling DocumentConverter."""

    def __init__(
        self,
        file_path: str,
        converter_factory: Optional[Callable[[], Any]] = None,
    ):
        self.file_path = file_path
        self._converter_factory = converter_factory

    def _build_converter(self) -> Any:
        if self._converter_factory is not None:
            return self._converter_factory()
        from docling.document_converter import DocumentConverter

        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
            from docling.document_converter import PdfFormatOption

            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_table_structure = True
            pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
            return DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
        except Exception as exc:
            logger.debug(f"Using default DocumentConverter options: {exc}")
            return DocumentConverter()

    def load(self) -> List[Document]:
        converter = self._build_converter()
        result = converter.convert(self.file_path)
        dl_doc = getattr(result, "document", result)
        return _extract_docling_items(dl_doc, self.file_path)
