"""text_loader.py - Plain Text & Log File Loader.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- TextLoader: Loads and extracts text from .txt, .log, and plain text files.
"""

from typing import List, Optional
import os
import time

from .base import BaseDocumentLoader, LoaderError
from ..documents.models import Document, DocumentMetadata, IngestionStatus


class TextLoader(BaseDocumentLoader):
    """
    Loader for plain text (.txt) and log files (.log, .text, .out).
    """

    SUPPORTED_EXTENSIONS = [".txt", ".log", ".text", ".out"]

    @property
    def supported_extensions(self) -> List[str]:
        return self.SUPPORTED_EXTENSIONS

    @property
    def default_file_type(self) -> str:
        return "text/plain"

    def load(self, file_path: str) -> Document:
        """Loads and extracts text from a plain text or log file."""
        norm_path = os.path.normpath(file_path).replace("\\", "/")
        source_name = os.path.basename(norm_path)
        ext = os.path.splitext(source_name)[1].lower()

        try:
            raw_text, encoding, file_size, checksum = self.safe_read_text(norm_path)
        except Exception as exc:
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type=self.default_file_type,
                status=IngestionStatus.FAILED,
                error_message=f"Failed to read file: {type(exc).__name__}: {str(exc)}"
            )

        # Check for empty file
        if not raw_text.strip():
            metadata = DocumentMetadata(
                source_name=source_name,
                source_path=norm_path,
                file_type=self.default_file_type,
                file_extension=ext,
                file_size_bytes=file_size,
                encoding=encoding,
                line_count=0,
                char_count=0,
                checksum_sha256=checksum,
                modified_at=os.path.getmtime(norm_path) if os.path.exists(norm_path) else time.time()
            )
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                raw_text=raw_text,
                file_type=self.default_file_type,
                metadata=metadata,
                status=IngestionStatus.EMPTY
            )

        # Preprocess text
        extracted_text = self.preprocessor.process(raw_text, preserve_code_structure=True)

        metadata = DocumentMetadata(
            source_name=source_name,
            source_path=norm_path,
            file_type=self.default_file_type,
            file_extension=ext,
            file_size_bytes=file_size,
            encoding=encoding,
            line_count=len(extracted_text.splitlines()),
            char_count=len(extracted_text),
            checksum_sha256=checksum,
            modified_at=os.path.getmtime(norm_path) if os.path.exists(norm_path) else time.time(),
            custom={"is_log_file": ext == ".log"}
        )

        return Document.create(
            source_path=norm_path,
            extracted_text=extracted_text,
            raw_text=raw_text,
            file_type=self.default_file_type,
            metadata=metadata,
            status=IngestionStatus.SUCCESS
        )
