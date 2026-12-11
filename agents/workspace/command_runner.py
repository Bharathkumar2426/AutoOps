"""command_runner.py - Controlled and Isolated Command Runner for AutoOps.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- ControlledCommandRunner: Strictly sandboxed process execution runner enforcing
  executable allowlists, argument sanitization, shell-less execution (shell=False),
  execution timeouts, output size limits, and audit logging.
- CommandExecutionResult: Structured result containing exit code, stdout, stderr,
  duration, and execution metadata.
- CommandSecurityViolation: Raised when a command violates security allowlists or
  contains injection vectors.
"""

from typing import Dict, Any, List, Optional, Union, Set
from dataclasses import dataclass, field
import subprocess
import shlex
import time
import sys
import os
import re

from .workspace import AuthorizedWorkspace
from ..safety.redaction import redact_secrets
from ..safety.audit import AuditLogger, AuditEventType


class CommandSecurityViolation(PermissionError):
    """Raised when a command violates the security allowlist or argument policy."""
    pass


@dataclass
class CommandExecutionResult:
    """Structured result of a controlled command execution."""
    command: List[str]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    status: str  # "success", "failed", "timeout", "rejected"
    error: Optional[str] = None
    output_truncated: bool = False
    timestamp: float = field(default_factory=time.time)

    @property
    def is_success(self) -> bool:
        """Returns True if command exited cleanly with code 0."""
        return self.returncode == 0 and self.status == "success"

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to dictionary."""
        return {
            "command": list(self.command),
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": round(self.duration_seconds, 4),
            "status": self.status,
            "error": self.error,
            "output_truncated": self.output_truncated,
            "timestamp": self.timestamp,
        }


class ControlledCommandRunner:
    """
    Controlled command execution engine for AutoOps agents.
    
    Security Invariants:
    1. NEVER invokes a shell (`shell=False`).
    2. Only permits pre-approved executables: `pytest`, `python`, `py`, `git`.
    3. Restricts `git` commands strictly to read-only subcommands (`status`, `diff`, `log`, `branch`).
    4. Prohibits destructive commands (`rm`, `del`, `format`, `rmdir`).
    5. Prohibits shell injection metacharacters (`;`, `&&`, `||`, `|`, `>`, `<`, `$`, `` ` ``, `\n`).
    6. Strictly binds execution working directory (`cwd`) to the authorized workspace root.
    7. Enforces execution timeouts and output buffer truncation.
    8. Redacts secrets from stdout and stderr.
    9. Records every execution attempt in the AuditLogger.
    """

    ALLOWED_BINARIES: Set[str] = {
        "pytest",
        "python",
        "py",
        "git",
    }

    ALLOWED_GIT_SUBCOMMANDS: Set[str] = {
        "status",
        "diff",
        "log",
        "branch",
        "rev-parse",
        "show",
    }

    FORBIDDEN_PATTERNS: List[str] = [
        ";",
        "&&",
        "||",
        "|",
        ">",
        ">>",
        "<",
        "`",
        "$",
        "\n",
        "\r",
    ]

    DEFAULT_TIMEOUT_SECONDS = 30.0
    DEFAULT_MAX_OUTPUT_BYTES = 50 * 1024  # 50 KB

    def __init__(
        self,
        workspace: AuthorizedWorkspace,
        audit_logger: Optional[AuditLogger] = None,
        default_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        self.workspace = workspace
        self.audit_logger = audit_logger
        self.default_timeout_seconds = default_timeout_seconds
        self.max_output_bytes = max_output_bytes

    def validate_command(self, cmd_args: List[str]) -> None:
        """
        Validates command against the security allowlist and anti-injection rules.
        Raises CommandSecurityViolation if the command is disallowed.
        """
        if not cmd_args:
            raise CommandSecurityViolation("Command argument list cannot be empty.")

        # Check binary allowlist
        raw_binary = cmd_args[0].strip()
        binary_name = os.path.basename(raw_binary).lower()
        if binary_name.endswith(".exe"):
            binary_name = binary_name[:-4]

        if binary_name not in self.ALLOWED_BINARIES:
            raise CommandSecurityViolation(
                f"Binary '{raw_binary}' is not permitted. Permitted executables: {sorted(list(self.ALLOWED_BINARIES))}"
            )

        # Check for shell metacharacters in any argument
        for arg in cmd_args:
            for pattern in self.FORBIDDEN_PATTERNS:
                if pattern in arg:
                    raise CommandSecurityViolation(
                        f"Argument '{arg}' contains forbidden shell metacharacter '{pattern}'."
                    )

        # Additional git subcommand policy
        if binary_name == "git":
            if len(cmd_args) < 2:
                raise CommandSecurityViolation("Git command requires a subcommand.")
            subcmd = cmd_args[1].lower().strip()
            if subcmd not in self.ALLOWED_GIT_SUBCOMMANDS:
                raise CommandSecurityViolation(
                    f"Git subcommand '{subcmd}' is forbidden. Permitted read-only subcommands: {sorted(list(self.ALLOWED_GIT_SUBCOMMANDS))}"
                )

        # Disallow python -c or eval calls that could run arbitrary code
        if binary_name in ("python", "py"):
            for idx, arg in enumerate(cmd_args[1:], start=1):
                if arg in ("-c", "--command"):
                    raise CommandSecurityViolation(
                        "Direct inline script execution (python -c) is forbidden in controlled command runner."
                    )

    _SENSITIVE_ENV_SUBSTRINGS = (
        "SECRET",
        "API_KEY",
        "TOKEN",
        "PASSWORD",
        "CREDENTIAL",
        "PRIVATE_KEY",
        "DATABASE_URL",
        "AUTH",
    )

    @classmethod
    def _build_isolated_env(cls) -> Dict[str, str]:
        """Builds a sanitized child environment removing credentials and API keys."""
        safe_env: Dict[str, str] = {}
        for k, v in os.environ.items():
            upper = k.upper()
            if any(sub in upper for sub in cls._SENSITIVE_ENV_SUBSTRINGS):
                continue
            safe_env[k] = v
        safe_env["PYTHONNOUSERSITE"] = "1"
        return safe_env

    def run_command(
        self,
        command: Union[List[str], str],
        timeout: Optional[float] = None,
        task_id: str = "command",
    ) -> CommandExecutionResult:
        """
        Executes an approved command within the authorized workspace.
        """
        if isinstance(command, str):
            cmd_args = shlex.split(command, posix=(sys.platform != "win32"))
        else:
            cmd_args = [str(c) for c in command]

        start_time = time.time()
        effective_timeout = timeout or self.default_timeout_seconds

        # 1. Security validation
        try:
            self.validate_command(cmd_args)
        except CommandSecurityViolation as viol:
            duration = time.time() - start_time
            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.SECURITY_VIOLATION,
                    actor_id="command_runner",
                    action="run_command_rejected",
                    status="rejected",
                    details={"command": cmd_args, "violation": str(viol)},
                )
            return CommandExecutionResult(
                command=cmd_args,
                returncode=-1,
                stdout="",
                stderr=str(viol),
                duration_seconds=duration,
                status="rejected",
                error=str(viol),
            )

        # 2. Audit request
        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.COMMAND_REQUESTED,
                actor_id="command_runner",
                action="execute",
                status="in_progress",
                details={"command": cmd_args, "cwd": self.workspace.root_path},
            )

        # 3. Execution (shell=False, isolated environment stripping secrets)
        try:
            proc = subprocess.run(
                cmd_args,
                cwd=self.workspace.root_path,
                env=self._build_isolated_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                timeout=effective_timeout,
            )
            duration = time.time() - start_time

            raw_stdout = proc.stdout.decode("utf-8", errors="replace")
            raw_stderr = proc.stderr.decode("utf-8", errors="replace")

            truncated = False
            if len(raw_stdout) > self.max_output_bytes:
                raw_stdout = raw_stdout[:self.max_output_bytes] + "\n... [TRUNCATED DUE TO SIZE LIMIT]"
                truncated = True
            if len(raw_stderr) > self.max_output_bytes:
                raw_stderr = raw_stderr[:self.max_output_bytes] + "\n... [TRUNCATED DUE TO SIZE LIMIT]"
                truncated = True

            clean_stdout = redact_secrets(raw_stdout)
            clean_stderr = redact_secrets(raw_stderr)

            status = "success" if proc.returncode == 0 else "failed"

            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.COMMAND_EXECUTED,
                    actor_id="command_runner",
                    action="execute_completed",
                    status=status,
                    details={
                        "command": cmd_args,
                        "returncode": proc.returncode,
                        "duration_seconds": round(duration, 4),
                    },
                )

            return CommandExecutionResult(
                command=cmd_args,
                returncode=proc.returncode,
                stdout=clean_stdout,
                stderr=clean_stderr,
                duration_seconds=duration,
                status=status,
                output_truncated=truncated,
            )

        except subprocess.TimeoutExpired:
            duration = time.time() - start_time
            err_msg = f"Command timed out after {effective_timeout:.1f} seconds."
            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.COMMAND_EXECUTED,
                    actor_id="command_runner",
                    action="execute_timeout",
                    status="timeout",
                    details={"command": cmd_args, "timeout_seconds": effective_timeout},
                )
            return CommandExecutionResult(
                command=cmd_args,
                returncode=-1,
                stdout="",
                stderr=err_msg,
                duration_seconds=duration,
                status="timeout",
                error=err_msg,
            )

        except Exception as exc:
            duration = time.time() - start_time
            err_msg = f"Command execution failed: {exc}"
            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.COMMAND_EXECUTED,
                    actor_id="command_runner",
                    action="execute_error",
                    status="failed",
                    details={"command": cmd_args, "error": str(exc)},
                )
            return CommandExecutionResult(
                command=cmd_args,
                returncode=-1,
                stdout="",
                stderr=err_msg,
                duration_seconds=duration,
                status="failed",
                error=err_msg,
            )

    def run_pytest(
        self,
        test_target: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        task_id: str = "pytest",
    ) -> CommandExecutionResult:
        """
        Convenience method to safely execute pytest on designated test targets.
        Uses sys.executable to ensure the correct active Python runtime.
        """
        # Resolve python executable safely
        python_bin = sys.executable or "python"
        cmd = [python_bin, "-m", "pytest"]

        if test_target:
            cmd.append(test_target)
        if extra_args:
            cmd.extend(extra_args)

        return self.run_command(command=cmd, timeout=timeout, task_id=task_id)
