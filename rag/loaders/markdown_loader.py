"""markdown_loader.py - Markdown Documentation File Loader.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- MarkdownLoader: Loads .md, .markdown files, extracting headers and documentation metadata.
"""

from typing import List, Optional, Dict, Any
import os
import re
import time

from .base import BaseDocumentLoader
from ..documents.models import Document, DocumentMetadata, IngestionStatus


class MarkdownLoader(BaseDocumentLoader):
    """
    Loader for markdown documentation files (.md, .markdown, .mdown, .mkd).
    """

    SUPPORTED_EXTENSIONS = [".md", ".markdown", ".mdown", ".mkd"]

    @property
    def supported_extensions(self) -> List[str]:
        return self.SUPPORTED_EXTENSIONS

    @property
    def default_file_type(self) -> str:
        return "text/markdown"

    def _extract_markdown_headers(self, text: str) -> List[str]:
        """Extracts top-level and second-level header titles."""
        headers = []
        for line in text.splitlines():
            line_s = line.strip()
            if line_s.startswith("#") and not line_s.startswith("####"):
                # Clean leading hashes
                title = re.sub(r"^#+\s*", "", line_s)
                if title:
                    headers.append(title)
        return headers

    def load(self, file_path: str) -> Document:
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
                error_message=f"Failed to read markdown file: {type(exc).__name__}: {str(exc)}"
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

        extracted_text = self.preprocessor.process(raw_text, preserve_code_structure=True)
        headers = self._extract_markdown_headers(extracted_text)
        doc_title = headers[0] if headers else os.path.splitext(source_name)[0]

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
            custom={
                "title": doc_title,
                "headers": headers[:10],
                "has_code_blocks": "```" in extracted_text
            }
        )

        return Document.create(
            source_path=norm_path,
            extracted_text=extracted_text,
            raw_text=raw_text,
            file_type=self.default_file_type,
            metadata=metadata,
            status=IngestionStatus.SUCCESS
        )
