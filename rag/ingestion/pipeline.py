"""pipeline.py - Reusable Knowledge Ingestion Pipeline.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- KnowledgeIngestionPipeline: End-to-end ingestion engine:
  * Accepts individual files, lists of files, or directory trees.
  * Enforces directory traversal boundaries and secret exclusions.
  * Dispatches to format-specific loaders via LoaderFactory.
  * Isolates individual file errors without interrupting batch ingestion.
  * Produces standardized IngestionReport containing Document objects and error logs.
"""

from typing import List, Optional, Dict, Any
import os
import time

from .security import SecurityValidator, SecurityValidationError
from .report import IngestionReport
from ..loaders.factory import LoaderFactory, get_default_loader_factory
from ..loaders.base import UnsupportedFormatError
from ..documents.models import Document, IngestionStatus
from ..documents.preprocessor import TextPreprocessor


class KnowledgeIngestionPipeline:
    """
    End-to-end knowledge ingestion pipeline for AutoOps engineering assets.
    """

    def __init__(
        self,
        loader_factory: Optional[LoaderFactory] = None,
        security_validator: Optional[SecurityValidator] = None,
        preprocessor: Optional[TextPreprocessor] = None
    ):
        self.loader_factory = loader_factory or get_default_loader_factory()
        self.security_validator = security_validator or SecurityValidator()
        self.preprocessor = preprocessor or TextPreprocessor()

    def ingest_file(
        self,
        file_path: str,
        authorized_root: Optional[str] = None
    ) -> Document:
        """
        Ingests a single file.

        Raises:
            SecurityValidationError: If the file violates path traversal or secret exclusions.
        """
        norm_path = os.path.normpath(file_path).replace("\\", "/")

        # 1. Path & security validation
        if authorized_root:
            validator = SecurityValidator(authorized_roots=[authorized_root])
            sec_err = validator.validate_file(norm_path)
        else:
            sec_err = self.security_validator.validate_file(norm_path)

        if sec_err:
            raise SecurityValidationError(sec_err)

        # 2. Check format support
        if not self.loader_factory.is_supported(norm_path):
            ext = os.path.splitext(norm_path)[1].lower()
            return Document.create(
                source_path=norm_path,
                extracted_text="",
                file_type="unknown",
                status=IngestionStatus.SKIPPED,
                error_message=f"Unsupported file format '{ext}'."
            )

        # 3. Load via specialized loader
        return self.loader_factory.load_document(norm_path)

    def ingest_files(
        self,
        file_paths: List[str],
        authorized_roots: Optional[List[str]] = None
    ) -> IngestionReport:
        """
        Ingests a list of files with error isolation across individual files.
        """
        start_time = time.perf_counter()
        report = IngestionReport(total_files_discovered=len(file_paths))

        validator = self.security_validator
        if authorized_roots:
            validator = SecurityValidator(authorized_roots=authorized_roots)

        for path in file_paths:
            norm_path = os.path.normpath(path).replace("\\", "/")

            # Security check
            sec_err = validator.validate_file(norm_path)
            if sec_err:
                report.add_skipped(norm_path, sec_err)
                continue

            # Format check
            if not self.loader_factory.is_supported(norm_path):
                ext = os.path.splitext(norm_path)[1].lower()
                report.add_skipped(norm_path, f"Unsupported file extension '{ext}'")
                continue

            try:
                doc = self.loader_factory.load_document(norm_path)
                report.add_document(doc)
            except Exception as exc:
                report.add_failed(norm_path, f"{type(exc).__name__}: {str(exc)}")

        report.elapsed_seconds = time.perf_counter() - start_time
        return report

    def ingest_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        authorized_roots: Optional[List[str]] = None,
        max_files: Optional[int] = None
    ) -> IngestionReport:
        """
        Recursively scans and ingests a directory tree, skipping ignored directories
        and secret files by default.
        """
        norm_dir = os.path.normpath(directory_path).replace("\\", "/")
        if not os.path.exists(norm_dir) or not os.path.isdir(norm_dir):
            report = IngestionReport()
            report.add_failed(norm_dir, f"Directory does not exist or is not a directory: {norm_dir}")
            return report

        # Discover candidate files
        candidate_files: List[str] = []
        validator = self.security_validator
        if authorized_roots:
            validator = SecurityValidator(authorized_roots=authorized_roots)

        if recursive:
            for root, dirs, files in os.walk(norm_dir):
                # Filter out ignored directories in-place so os.walk does not recurse into them
                dirs[:] = [d for d in dirs if not validator.is_ignored_directory(d)]

                for f in files:
                    full_path = os.path.normpath(os.path.join(root, f)).replace("\\", "/")
                    candidate_files.append(full_path)
                    if max_files and len(candidate_files) >= max_files:
                        break
                if max_files and len(candidate_files) >= max_files:
                    break
        else:
            for entry in os.listdir(norm_dir):
                full_path = os.path.normpath(os.path.join(norm_dir, entry)).replace("\\", "/")
                if os.path.isfile(full_path):
                    candidate_files.append(full_path)
                    if max_files and len(candidate_files) >= max_files:
                        break

        # Process the discovered file candidates
        report = self.ingest_files(candidate_files, authorized_roots=authorized_roots)
        return report
