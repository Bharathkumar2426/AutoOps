"""pdf_loader.py - PDF Document Loader with Optional Dependency Support.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- PDFLoader: Extracts text page-by-page from PDF documents.
- Optional dependency detection: Supports pypdf, pymupdf (fitz), or pdfplumber.
- Dependency injection support: Accepts a custom extractor callable for testing or custom OCR engines.
- Graceful degradation: Reports informative skip/error messages when PDF dependencies are absent.
"""

from typing import List, Optional, Callable, Dict, Any
import os
import hashlib
import time

from .base import BaseDocumentLoader, OptionalDependencyError
from ..documents.models import Document, DocumentMetadata, IngestionStatus


class PDFLoader(BaseDocumentLoader):
    """
    Loader for PDF (.pdf) documents.
    """

    SUPPORTED_EXTENSIONS = [".pdf"]

    def __init__(
        self,
        max_file_bytes: Optional[int] = None,
        custom_extractor: Optional[Callable[[str], str]] = None,
        raise_on_missing_dependency: bool = False
    ):
        super().__init__(max_file_bytes=max_file_bytes)
        self.custom_extractor = custom_extractor
        self.raise_on_missing_dependency = raise_on_missing_dependency

    @property
    def supported_extensions(self) -> List[str]:
        return self.SUPPORTED_EXTENSIONS

    @property
    def default_file_type(self) -> str:
        return "application/pdf"

    def is_dependency_available(self) -> bool:
        """Checks if any supported PDF parsing package is installed."""
        if self.custom_extractor is not None:
            return True
        for pkg in ["pypdf", "fitz", "pdfplumber"]:
            try:
                __import__(pkg)
                return True
            except ImportError:
                continue
        return False

    def _extract_text_via_installed_library(self, file_path: str) -> tuple[str, int]:
        """Attempts text extraction via available third-party PDF libraries."""
        # 1. Try pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            num_pages = len(reader.pages)
            pages_text = []
            for i, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                pages_text.append(txt)
            return "\n\n".join(pages_text), num_pages
        except ImportError:
            pass

        # 2. Try PyMuPDF (fitz)
        try:
            import fitz
            doc = fitz.open(file_path)
            num_pages = len(doc)
            pages_text = [page.get_text() for page in doc]
            return "\n\n".join(pages_text), num_pages
        except ImportError:
            pass

        # 3. Try pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                num_pages = len(pdf.pages)
                pages_text = [p.extract_text() or "" for p in pdf.pages]
            return "\n\n".join(pages_text), num_pages
        except ImportError:
            pass

        raise OptionalDependencyError(
            "PDF extraction requires an installed PDF library. Please install pypdf via 'pip install pypdf'.",
            package_name="pypdf",
            install_cmd="pip install pypdf"
        )

    def load(self, file_path: str) -> Document:
        norm_path = os.path.normpath(file_path).replace("\\", "/")
        source_name = os.path.basename(norm_path)
        ext = os.path.splitext(source_name)[1].lower()

        if not os.path.exists(norm_path):
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type=self.default_file_type,
                status=IngestionStatus.FAILED,
                error_message=f"File not found: {norm_path}"
            )

        file_size = os.path.getsize(norm_path)
        if file_size > self.max_file_bytes:
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type=self.default_file_type,
                status=IngestionStatus.FAILED,
                error_message=f"File size ({file_size} bytes) exceeds limit ({self.max_file_bytes} bytes)."
            )

        # Check checksum
        with open(norm_path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()

        # Extract text
        raw_text = ""
        page_count = 1
        try:
            if self.custom_extractor is not None:
                raw_text = self.custom_extractor(norm_path)
            else:
                raw_text, page_count = self._extract_text_via_installed_library(norm_path)
        except OptionalDependencyError as dep_err:
            if self.raise_on_missing_dependency:
                raise dep_err
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type=self.default_file_type,
                status=IngestionStatus.SKIPPED,
                error_message=str(dep_err)
            )
        except Exception as exc:
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type=self.default_file_type,
                status=IngestionStatus.FAILED,
                error_message=f"PDF extraction error: {type(exc).__name__}: {str(exc)}"
            )

        # Check for empty text
        if not raw_text.strip():
            metadata = DocumentMetadata(
                source_name=source_name,
                source_path=norm_path,
                file_type=self.default_file_type,
                file_extension=ext,
                file_size_bytes=file_size,
                encoding="binary",
                line_count=0,
                char_count=0,
                checksum_sha256=checksum,
                modified_at=os.path.getmtime(norm_path),
                custom={"page_count": page_count}
            )
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                raw_text=raw_text,
                file_type=self.default_file_type,
                metadata=metadata,
                status=IngestionStatus.EMPTY
            )

        extracted_text = self.preprocessor.process(raw_text, preserve_code_structure=True)

        metadata = DocumentMetadata(
            source_name=source_name,
            source_path=norm_path,
            file_type=self.default_file_type,
            file_extension=ext,
            file_size_bytes=file_size,
            encoding="binary",
            line_count=len(extracted_text.splitlines()),
            char_count=len(extracted_text),
            checksum_sha256=checksum,
            modified_at=os.path.getmtime(norm_path),
            custom={"page_count": page_count}
        )

        return Document.create(
            source_path=norm_path,
            extracted_text=extracted_text,
            raw_text=raw_text,
            file_type=self.default_file_type,
            metadata=metadata,
            status=IngestionStatus.SUCCESS
        )
