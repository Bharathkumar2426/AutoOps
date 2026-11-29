"""factory.py - Document Loader Factory & Registry.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- LoaderFactory: Dynamic registry mapping file extensions to specialized document loaders.
- get_loader_for_file: Helper resolving the correct loader instance.
"""

from typing import Dict, List, Optional
import os

from .base import BaseDocumentLoader, UnsupportedFormatError
from .text_loader import TextLoader
from .markdown_loader import MarkdownLoader
from .code_loader import CodeLoader
from .pdf_loader import PDFLoader
from ..documents.models import Document


class LoaderFactory:
    """
    Factory and registry for format-specific document loaders.
    """

    def __init__(self, load_defaults: bool = True, max_file_bytes: Optional[int] = None):
        self.max_file_bytes = max_file_bytes
        self._loaders: List[BaseDocumentLoader] = []
        self._extension_map: Dict[str, BaseDocumentLoader] = {}

        if load_defaults:
            self.register_loader(TextLoader(max_file_bytes=max_file_bytes))
            self.register_loader(MarkdownLoader(max_file_bytes=max_file_bytes))
            self.register_loader(CodeLoader(max_file_bytes=max_file_bytes))
            self.register_loader(PDFLoader(max_file_bytes=max_file_bytes))

    def register_loader(self, loader: BaseDocumentLoader) -> "LoaderFactory":
        """Registers a loader instance and binds all its supported extensions."""
        self._loaders.append(loader)
        for ext in loader.supported_extensions:
            self._extension_map[ext.lower()] = loader
        return self

    def is_supported(self, file_path: str) -> bool:
        """Checks if a file extension has a registered loader."""
        ext = os.path.splitext(file_path)[1].lower()
        return ext in self._extension_map

    def get_loader(self, file_path: str) -> BaseDocumentLoader:
        """
        Retrieves the registered loader for the specified file extension.
        Raises UnsupportedFormatError if no matching loader is registered.
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self._extension_map:
            supported = sorted(list(self._extension_map.keys()))
            raise UnsupportedFormatError(
                f"Unsupported file format '{ext}' for file '{file_path}'. "
                f"Supported extensions: {supported}"
            )
        return self._extension_map[ext]

    def load_document(self, file_path: str) -> Document:
        """Convenience method loading a document using the resolved loader."""
        loader = self.get_loader(file_path)
        return loader.load(file_path)

    def get_supported_extensions(self) -> List[str]:
        """Returns sorted list of all registered extensions."""
        return sorted(list(self._extension_map.keys()))


# Global default factory instance
_DEFAULT_FACTORY: Optional[LoaderFactory] = None


def get_default_loader_factory() -> LoaderFactory:
    """Retrieves or creates the global default LoaderFactory."""
    global _DEFAULT_FACTORY
    if _DEFAULT_FACTORY is None:
        _DEFAULT_FACTORY = LoaderFactory()
    return _DEFAULT_FACTORY
