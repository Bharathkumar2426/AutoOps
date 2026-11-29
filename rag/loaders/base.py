"""base.py - Abstract Base Document Loader & Safe Reading Utilities.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- BaseDocumentLoader: Abstract base class for all file format loaders.
- Safe file reading with encoding fallback (UTF-8, UTF-8-sig, Latin-1, CP-1252, replace).
- Multi-tier error handling (file not found, unreadable, empty).
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Dict, Any
import os
import hashlib
import time

from ..documents.models import Document, DocumentMetadata, IngestionStatus
from ..documents.preprocessor import TextPreprocessor


class LoaderError(Exception):
    """Base exception for document loading errors."""
    pass


class UnsupportedFormatError(LoaderError):
    """Raised when an unsupported file format is encountered."""
    pass


class OptionalDependencyError(LoaderError):
    """Raised when a file loader requires an uninstalled optional package (e.g. pypdf)."""
    def __init__(self, message: str, package_name: str, install_cmd: str):
        super().__init__(message)
        self.package_name = package_name
        self.install_cmd = install_cmd


class BaseDocumentLoader(ABC):
    """
    Abstract base loader defining format extraction contracts and safe IO utilities.
    """

    DEFAULT_MAX_FILE_BYTES: int = 10 * 1024 * 1024  # 10 MB default limit

    def __init__(self, max_file_bytes: Optional[int] = None, preprocessor: Optional[TextPreprocessor] = None):
        self.max_file_bytes = max_file_bytes or self.DEFAULT_MAX_FILE_BYTES
        self.preprocessor = preprocessor or TextPreprocessor()

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """List of lowercase file extensions handled by this loader (e.g. ['.txt', '.log'])."""
        pass

    @property
    @abstractmethod
    def default_file_type(self) -> str:
        """MIME / descriptive type for documents loaded by this loader."""
        pass

    @abstractmethod
    def load(self, file_path: str) -> Document:
        """
        Loads and extracts content from a file, returning a standardized Document object.
        Must handle errors gracefully without crashing the ingestion process.
        """
        pass

    def can_load(self, file_path: str) -> bool:
        """Checks if this loader supports the specified file extension."""
        ext = os.path.splitext(file_path)[1].lower()
        return ext in self.supported_extensions

    def safe_read_text(self, file_path: str) -> Tuple[str, str, int, str]:
        """
        Safely reads file text trying multiple encodings:
        1. utf-8
        2. utf-8-sig
        3. latin-1 / cp1252
        4. utf-8 with replace

        Returns:
            Tuple of (text, encoding_used, file_size_bytes, sha256_checksum)
        Raises:
            FileNotFoundError, PermissionError, LoaderError
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        if not os.path.isfile(file_path):
            raise LoaderError(f"Path is not a regular file: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size > self.max_file_bytes:
            raise LoaderError(
                f"File size ({file_size} bytes) exceeds maximum permitted limit of {self.max_file_bytes} bytes."
            )

        with open(file_path, "rb") as f:
            raw_bytes = f.read()

        checksum = hashlib.sha256(raw_bytes).hexdigest()

        # Handle 0-byte files
        if len(raw_bytes) == 0:
            return "", "utf-8", 0, checksum

        # Encoding fallback hierarchy
        encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        for enc in encodings_to_try:
            try:
                decoded = raw_bytes.decode(enc)
                return decoded, enc, file_size, checksum
            except UnicodeDecodeError:
                continue

        # Final resilient fallback
        decoded = raw_bytes.decode("utf-8", errors="replace")
        return decoded, "utf-8-replace", file_size, checksum
