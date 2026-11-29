"""security.py - Path Traversal Prevention & Secret File Exclusion.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- SecurityValidator: Enforces security boundaries during document ingestion:
  * Path traversal prevention (restricting ingestion to authorized directory boundaries).
  * Secret and credential file exclusion (.env, *.pem, *.key, id_rsa, etc.).
  * Common build and dependency directory exclusions (.git, node_modules, .venv, __pycache__).
  * File size limits to prevent Denial of Service (DoS) / OOM crashes.
"""

from typing import List, Optional, Set
import os
import fnmatch


# Common directories that must be excluded by default
DEFAULT_IGNORED_DIRECTORIES: Set[str] = {
    ".git",
    ".github",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".idea",
    ".vscode",
    "build",
    "dist",
    ".tox",
    ".mypy_cache",
    ".ruff_cache",
    "htmlcov",
    ".coverage",
}

# Patterns for secret files, credentials, and private keys that must NEVER be ingested
DEFAULT_SECRET_PATTERNS: List[str] = [
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.pkcs12",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "credentials.json",
    "secret*.json",
    "secrets.yaml",
    "secrets.yml",
    "*.secret",
    "*.passwd",
    "*.shadow",
]


class SecurityValidationError(PermissionError):
    """Raised when a file or path violates ingestion security boundaries."""
    pass


class SecurityValidator:
    """
    Validates filesystem paths against directory traversal, secrets, and size limits.
    """

    def __init__(
        self,
        authorized_roots: Optional[List[str]] = None,
        ignored_directories: Optional[Set[str]] = None,
        secret_patterns: Optional[List[str]] = None,
        max_file_size_bytes: int = 10 * 1024 * 1024,  # 10 MB
        allow_hidden_files: bool = False
    ):
        self.authorized_roots = [
            os.path.realpath(os.path.abspath(r)) for r in (authorized_roots or [])
        ]
        self.ignored_directories = ignored_directories or DEFAULT_IGNORED_DIRECTORIES.copy()
        self.secret_patterns = secret_patterns or DEFAULT_SECRET_PATTERNS.copy()
        self.max_file_size_bytes = max_file_size_bytes
        self.allow_hidden_files = allow_hidden_files

    def is_safe_path(self, target_path: str) -> bool:
        """
        Verifies that target_path resides inside at least one authorized root directory.
        Protects against path traversal attacks (e.g. ../../etc/passwd or symlink escapes).
        """
        if not self.authorized_roots:
            return True  # If no roots are restricted, all paths within policy are permitted

        target_real = os.path.realpath(os.path.abspath(target_path))
        for root in self.authorized_roots:
            # Check if target_real is inside root
            common = os.path.commonpath([root, target_real])
            if common == root:
                return True
        return False

    def is_secret_file(self, file_path: str) -> bool:
        """Checks if the filename matches any secret or credential pattern."""
        filename = os.path.basename(file_path).lower()
        for pattern in self.secret_patterns:
            if fnmatch.fnmatch(filename, pattern.lower()):
                return True
        return False

    def is_ignored_directory(self, dir_name: str) -> bool:
        """Checks if a directory name should be skipped during recursive traversal."""
        base_name = os.path.basename(dir_name)
        if base_name in self.ignored_directories:
            return True
        if not self.allow_hidden_files and base_name.startswith(".") and base_name != ".":
            return True
        return False

    def validate_file(self, file_path: str) -> Optional[str]:
        """
        Validates whether a file can be safely ingested.
        Returns None if valid, or a descriptive rejection reason string if prohibited.
        """
        # 1. Path traversal check
        if not self.is_safe_path(file_path):
            return f"Security rejection: Path traversal outside authorized root directories ({file_path})"

        # 2. Secret check
        if self.is_secret_file(file_path):
            return f"Security rejection: File matches prohibited secret/credential pattern ({os.path.basename(file_path)})"

        # 3. Hidden file check
        filename = os.path.basename(file_path)
        if not self.allow_hidden_files and filename.startswith("."):
            return f"Security rejection: Hidden files are excluded by default ({filename})"

        # 4. Existence and size check
        if os.path.exists(file_path):
            if not os.path.isfile(file_path):
                return f"Validation error: Path is not a regular file ({file_path})"
            size = os.path.getsize(file_path)
            if size > self.max_file_size_bytes:
                return f"Security rejection: File size ({size} bytes) exceeds limit ({self.max_file_size_bytes} bytes)"

        return None
