"""rag.loaders - Format-Specific Document Loaders.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)
"""

from .base import (
    BaseDocumentLoader,
    LoaderError,
    UnsupportedFormatError,
    OptionalDependencyError,
)

from .text_loader import (
    TextLoader,
)

from .markdown_loader import (
    MarkdownLoader,
)

from .code_loader import (
    CodeLoader,
    LANGUAGE_MAP,
)

from .pdf_loader import (
    PDFLoader,
)

from .factory import (
    LoaderFactory,
    get_default_loader_factory,
)

__all__ = [
    "BaseDocumentLoader",
    "LoaderError",
    "UnsupportedFormatError",
    "OptionalDependencyError",
    "TextLoader",
    "MarkdownLoader",
    "CodeLoader",
    "LANGUAGE_MAP",
    "PDFLoader",
    "LoaderFactory",
    "get_default_loader_factory",
]
