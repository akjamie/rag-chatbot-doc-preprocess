from langchain_community.document_loaders import Docx2txtLoader
from langchain_core.document_loaders import BaseLoader

from preprocess.loader.base_loader import DocumentLoader
from preprocess.loader.docling_loader import DoclingBaseLoader, is_docling_available


class DocxDocLoader(DocumentLoader):
    def get_loader(self, file_path: str) -> BaseLoader:
        if self.is_supported_file_extension(file_path):
            parser = self.base_config.get_embedding_config("parser", "docling")
            if parser != "legacy" and is_docling_available():
                return DoclingBaseLoader(file_path)
            return Docx2txtLoader(file_path)

    def is_supported_file_extension(self, file_path: str) -> bool:
        if file_path is not None and file_path.endswith(".docx"):
            return True

        return False