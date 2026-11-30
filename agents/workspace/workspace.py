"""workspace.py - Authorized Workspace Security and File Inspection Engine.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- AuthorizedWorkspace: Bounded workspace manager strictly restricting file operations
  to authorized workspace roots, preventing path traversal, symlink escapes, and size overruns.
- UnauthorizedWorkspaceAccessError: Raised on any unauthorized directory or path access attempt.
- FileSizeLimitExceededError: Raised when file size exceeds configured safety threshold.
"""

from typing import Dict, Any, List, Optional, Set
import os
import fnmatch
import logging

from ..safety.redaction import redact_secrets
from ..safety.audit import AuditLogger, AuditEventType

logger = logging.getLogger(__name__)


class UnauthorizedWorkspaceAccessError(PermissionError):
    """Raised when an operation attempts to access or resolve paths outside authorized workspace."""
    pass


class FileSizeLimitExceededError(ValueError):
    """Raised when an operation attempts to read a file exceeding safety size limits."""
    pass


class AuthorizedWorkspace:
    """
    Security container governing file inspection within designated workspace boundaries.
    
    Guarantees:
    - Path traversal protection (resolves canonical path, prevents '..' and symlink escapes).
    - File size safety limits to protect agent memory.
    - Directory recursion depth bounds.
    - Read-only inspection by default; modifications require SafePatcher and ApprovalRequest.
    - Redacts secrets when requested.
    """

    DEFAULT_MAX_FILE_SIZE = 1024 * 1024  # 1 MB
    DEFAULT_MAX_DEPTH = 6
    DEFAULT_MAX_FILES = 500
    IGNORED_DIRS: Set[str] = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".venv",
        "venv",
        "node_modules",
        ".autoops_backups",
        ".idea",
        ".vscode",
    }

    def __init__(
        self,
        root_path: str,
        audit_logger: Optional[AuditLogger] = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE,
        max_depth: int = DEFAULT_MAX_DEPTH,
    ) -> None:
        if not root_path or not str(root_path).strip():
            raise ValueError("AuthorizedWorkspace root_path cannot be empty.")

        abs_root = os.path.abspath(root_path)
        if not os.path.exists(abs_root):
            raise FileNotFoundError(f"Authorized workspace path does not exist: {abs_root}")
        if not os.path.isdir(abs_root):
            raise NotADirectoryError(f"Authorized workspace root must be a directory: {abs_root}")

        self.root_path = os.path.realpath(abs_root)
        self.audit_logger = audit_logger
        self.max_file_size_bytes = max_file_size_bytes
        self.max_depth = max_depth

    def resolve_safe_path(self, target_path: str) -> str:
        """
        Resolves canonical path and verifies it resides within authorized root.
        Raises UnauthorizedWorkspaceAccessError if path escapes boundaries.
        """
        if not target_path or not str(target_path).strip():
            raise ValueError("Target path cannot be empty.")

        # Combine with root if relative
        if not os.path.isabs(target_path):
            candidate = os.path.join(self.root_path, target_path)
        else:
            candidate = target_path

        # Resolve real path (canonicalizes .., resolves symlinks)
        real_target = os.path.realpath(os.path.abspath(candidate))

        # Check boundary confinement
        try:
            common = os.path.commonpath([real_target, self.root_path])
        except ValueError:
            # Different drive letters on Windows (e.g. C: vs D:)
            raise UnauthorizedWorkspaceAccessError(
                f"Unauthorized workspace escape: target '{target_path}' on different drive than root '{self.root_path}'."
            )

        if common != self.root_path:
            raise UnauthorizedWorkspaceAccessError(
                f"Unauthorized workspace access denied: target '{target_path}' escapes authorized root '{self.root_path}'."
            )

        return real_target

    def to_relative_path(self, safe_path: str) -> str:
        """Converts an absolute safe path within workspace to a relative path."""
        return os.path.relpath(safe_path, self.root_path).replace("\\", "/")

    def file_exists(self, path: str) -> bool:
        """Checks if safe path exists and is a file."""
        try:
            safe = self.resolve_safe_path(path)
            return os.path.isfile(safe)
        except (UnauthorizedWorkspaceAccessError, ValueError):
            return False

    def directory_exists(self, path: str) -> bool:
        """Checks if safe path exists and is a directory."""
        try:
            safe = self.resolve_safe_path(path)
            return os.path.isdir(safe)
        except (UnauthorizedWorkspaceAccessError, ValueError):
            return False

    def read_file(
        self,
        path: str,
        max_bytes: Optional[int] = None,
        redact: bool = False,
        task_id: str = "workspace",
    ) -> str:
        """
        Reads a safe file within workspace, enforcing size limits and optional secret redaction.
        """
        safe_path = self.resolve_safe_path(path)
        if not os.path.exists(safe_path):
            raise FileNotFoundError(f"File not found within authorized workspace: '{path}'")
        if os.path.isdir(safe_path):
            raise IsADirectoryError(f"Path is a directory, not a file: '{path}'")

        limit = max_bytes or self.max_file_size_bytes
        file_size = os.path.getsize(safe_path)
        if file_size > limit:
            raise FileSizeLimitExceededError(
                f"File '{path}' size ({file_size} bytes) exceeds safety limit ({limit} bytes)."
            )

        try:
            with open(safe_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(limit)
        except Exception as exc:
            raise IOError(f"Failed to read file '{path}': {exc}") from exc

        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.WORKSPACE_ACCESS,
                actor_id="workspace_reader",
                action="read_file",
                status="success",
                details={"file": self.to_relative_path(safe_path), "bytes_read": len(content)},
            )

        if redact:
            return redact_secrets(content)
        return content

    def list_files(
        self,
        directory: str = "",
        pattern: Optional[str] = None,
        recursive: bool = True,
        max_files: int = DEFAULT_MAX_FILES,
        task_id: str = "workspace",
    ) -> List[str]:
        """
        Safely lists files in authorized workspace matching optional pattern.
        Returns normalized relative paths (using forward slashes).
        """
        safe_dir = self.resolve_safe_path(directory) if directory else self.root_path
        if not os.path.isdir(safe_dir):
            raise NotADirectoryError(f"Specified path is not a directory: '{directory}'")

        results: List[str] = []
        start_depth = safe_dir.rstrip(os.sep).count(os.sep)

        for root, dirs, files in os.walk(safe_dir):
            # Prune ignored directories
            dirs[:] = [d for d in dirs if d not in self.IGNORED_DIRS]

            # Depth limit enforcement
            current_depth = root.rstrip(os.sep).count(os.sep) - start_depth
            if current_depth >= self.max_depth:
                dirs.clear()
                continue

            for fname in files:
                if pattern and not fnmatch.fnmatch(fname, pattern):
                    continue

                full_path = os.path.join(root, fname)
                rel_path = self.to_relative_path(full_path)
                results.append(rel_path)

                if len(results) >= max_files:
                    break

            if not recursive or len(results) >= max_files:
                break

        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.WORKSPACE_ACCESS,
                actor_id="workspace_scanner",
                action="list_files",
                status="success",
                details={
                    "directory": self.to_relative_path(safe_dir) if safe_dir != self.root_path else ".",
                    "file_count": len(results),
                    "pattern": pattern,
                },
            )

        return sorted(results)

    def gather_evidence(
        self,
        file_paths: List[str],
        task_id: str = "workspace",
    ) -> Dict[str, str]:
        """
        Safely collects file contents for an explicit list of relevant files.
        """
        evidence: Dict[str, str] = {}
        for p in file_paths:
            try:
                content = self.read_file(p, redact=True, task_id=task_id)
                safe_rel = self.to_relative_path(self.resolve_safe_path(p))
                evidence[safe_rel] = content
            except Exception as exc:
                logger.debug("Could not gather evidence from '%s': %s", p, exc)
        return evidence

    def inspect_structure(self, max_depth: int = 3) -> Dict[str, Any]:
        """
        Constructs a structured map of workspace directories and files.
        """
        def _build_tree(curr_dir: str, depth: int) -> Dict[str, Any]:
            if depth > max_depth:
                return {"_truncated": True}

            node: Dict[str, Any] = {"files": [], "directories": {}}
            try:
                entries = sorted(os.listdir(curr_dir))
            except PermissionError:
                return {"_error": "Permission denied"}

            for entry in entries:
                if entry in self.IGNORED_DIRS:
                    continue
                full_path = os.path.join(curr_dir, entry)
                if os.path.isdir(full_path):
                    node["directories"][entry] = _build_tree(full_path, depth + 1)
                elif os.path.isfile(full_path):
                    node["files"].append(entry)
            return node

        return {
            "root": self.root_path,
            "tree": _build_tree(self.root_path, 1),
        }
