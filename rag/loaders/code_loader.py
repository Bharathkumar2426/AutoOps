"""code_loader.py - Multi-Language Source Code & Structured Config Loader.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- CodeLoader: Loads and extracts source code and configuration files across 12+ programming
  and markup languages while preserving indentation, syntax, and comments without executing code.
"""

from typing import List, Optional, Dict, Any
import os
import time

from .base import BaseDocumentLoader
from ..documents.models import Document, DocumentMetadata, IngestionStatus


LANGUAGE_MAP = {
    ".py": "python",
    ".pyi": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".sql": "sql",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "config",
    ".sh": "shell",
    ".bash": "shell",
}


class CodeLoader(BaseDocumentLoader):
    """
    Loader for source code and technical configuration files.
    """

    @property
    def supported_extensions(self) -> List[str]:
        return list(LANGUAGE_MAP.keys())

    @property
    def default_file_type(self) -> str:
        return "text/x-source-code"

    def get_language(self, extension: str) -> str:
        return LANGUAGE_MAP.get(extension.lower(), "unknown")

    def load(self, file_path: str) -> Document:
        norm_path = os.path.normpath(file_path).replace("\\", "/")
        source_name = os.path.basename(norm_path)
        ext = os.path.splitext(source_name)[1].lower()
        language = self.get_language(ext)
        file_type = f"code/{language}" if language != "unknown" else self.default_file_type

        try:
            raw_text, encoding, file_size, checksum = self.safe_read_text(norm_path)
        except Exception as exc:
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type=file_type,
                status=IngestionStatus.FAILED,
                error_message=f"Failed to read source-code file: {type(exc).__name__}: {str(exc)}"
            )

        # Check for empty file
        if not raw_text.strip():
            metadata = DocumentMetadata(
                source_name=source_name,
                source_path=norm_path,
                file_type=file_type,
                file_extension=ext,
                file_size_bytes=file_size,
                encoding=encoding,
                line_count=0,
                char_count=0,
                checksum_sha256=checksum,
                modified_at=os.path.getmtime(norm_path) if os.path.exists(norm_path) else time.time(),
                custom={"language": language}
            )
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                raw_text=raw_text,
                file_type=file_type,
                metadata=metadata,
                status=IngestionStatus.EMPTY
            )

        # Preprocess preserving exact leading indentation
        extracted_text = self.preprocessor.process(raw_text, preserve_code_structure=True)

        lines = extracted_text.splitlines()
        code_lines = [l for l in lines if l.strip() and not l.strip().startswith(("#", "//", "/*", "*"))]

        metadata = DocumentMetadata(
            source_name=source_name,
            source_path=norm_path,
            file_type=file_type,
            file_extension=ext,
            file_size_bytes=file_size,
            encoding=encoding,
            line_count=len(lines),
            char_count=len(extracted_text),
            checksum_sha256=checksum,
            modified_at=os.path.getmtime(norm_path) if os.path.exists(norm_path) else time.time(),
            custom={
                "language": language,
                "effective_code_lines": len(code_lines),
                "is_configuration": ext in [".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"],
            }
        )

        return Document.create(
            source_path=norm_path,
            extracted_text=extracted_text,
            raw_text=raw_text,
            file_type=file_type,
            metadata=metadata,
            status=IngestionStatus.SUCCESS
        )
