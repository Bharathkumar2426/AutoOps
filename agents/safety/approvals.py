"""approvals.py - Human Approval and Permission Management System.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- ActionType: Classification of sensitive operations requiring human review.
- ApprovalStatus: Lifecycle state of approval requests (pending, approved, rejected, expired, cancelled).
- RiskLevel: Risk severity assessment (low, medium, high, critical).
- ApprovalRequest: Structured proposal presented to human operator.
- HumanApprovalManager: Thread-safe repository managing approval gating.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum
import time
import uuid
import threading


class ActionType(str, enum.Enum):
    """Types of sensitive engineering actions requiring human authorization."""
    FILE_WRITE = "file_write"
    FILE_DELETE = "file_delete"
    PATCH_APPLY = "patch_apply"
    COMMAND_EXECUTE = "command_execute"
    GIT_OPERATION = "git_operation"
    DEPLOYMENT = "deployment"


class ApprovalStatus(str, enum.Enum):
    """Lifecycle status of an approval request."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class RiskLevel(str, enum.Enum):
    """Assessed risk of the requested action."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ApprovalError(PermissionError):
    """Base error raised on approval gate violations."""
    pass


class ApprovalExpiredError(ApprovalError):
    """Raised when attempting to decide on an expired request."""
    pass


class ApprovalRejectedError(ApprovalError):
    """Raised when attempting an action that was rejected by the operator."""
    pass


@dataclass
class ApprovalRequest:
    """
    Formal proposal presented to human operator before executing sensitive actions.
    
    Guarantees:
    - Never automatically approved.
    - Explicit description, diff preview, and risk rationale.
    - Full decision audit record (timestamp, decided_by, decision_reason).
    """
    request_id: str
    task_id: str
    action_type: ActionType
    description: str
    risk_level: RiskLevel
    risk_explanation: str
    requester_id: str
    target_path: Optional[str] = None
    diff_content: Optional[str] = None
    command: Optional[List[str]] = None
    status: ApprovalStatus = ApprovalStatus.PENDING
    timeout_seconds: Optional[float] = 300.0  # 5 minutes default
    created_at: float = field(default_factory=time.time)
    decided_at: Optional[float] = None
    decided_by: Optional[str] = None
    decision_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_approved(self) -> bool:
        """Returns True only if explicitly approved and not expired."""
        if self.is_expired:
            return False
        return self.status == ApprovalStatus.APPROVED

    @property
    def is_pending(self) -> bool:
        """Returns True if awaiting human decision."""
        if self.is_expired:
            return False
        return self.status == ApprovalStatus.PENDING

    @property
    def is_expired(self) -> bool:
        """Checks if request has timed out without a decision."""
        if self.status in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED, ApprovalStatus.CANCELLED):
            return False
        if self.status == ApprovalStatus.EXPIRED:
            return True
        if self.timeout_seconds is not None:
            if (time.time() - self.created_at) > self.timeout_seconds:
                return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Serializes approval request to dictionary."""
        return {
            "request_id": self.request_id,
            "task_id": self.task_id,
            "action_type": self.action_type.value,
            "description": self.description,
            "target_path": self.target_path,
            "diff_content": self.diff_content,
            "command": list(self.command) if self.command else None,
            "risk_level": self.risk_level.value,
            "risk_explanation": self.risk_explanation,
            "requester_id": self.requester_id,
            "status": ApprovalStatus.EXPIRED.value if self.is_expired else self.status.value,
            "created_at": self.created_at,
            "decided_at": self.decided_at,
            "decided_by": self.decided_by,
            "decision_reason": self.decision_reason,
            "metadata": dict(self.metadata),
        }


class HumanApprovalManager:
    """
    Thread-safe human approval governance engine.
    
    Invariants:
    1. NEVER auto-approves actions.
    2. Enforces explicit operator confirmation before sensitive operations execute.
    3. Manages timeouts, expirations, and decision histories.
    """

    def __init__(self) -> None:
        self._requests: Dict[str, ApprovalRequest] = {}
        self._lock = threading.RLock()

    def request_approval(
        self,
        task_id: str,
        action_type: ActionType,
        description: str,
        risk_level: RiskLevel,
        risk_explanation: str,
        requester_id: str,
        target_path: Optional[str] = None,
        diff_content: Optional[str] = None,
        command: Optional[List[str]] = None,
        timeout_seconds: Optional[float] = 300.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Creates and registers a new pending approval request."""
        req_id = f"appr_{uuid.uuid4().hex[:8]}"
        req = ApprovalRequest(
            request_id=req_id,
            task_id=task_id,
            action_type=action_type,
            description=description,
            risk_level=risk_level,
            risk_explanation=risk_explanation,
            requester_id=requester_id,
            target_path=target_path,
            diff_content=diff_content,
            command=command,
            status=ApprovalStatus.PENDING,
            timeout_seconds=timeout_seconds,
            metadata=metadata or {},
        )
        with self._lock:
            self._requests[req_id] = req
        return req

    def get_request(self, request_id: str) -> ApprovalRequest:
        """Retrieves request by ID, updating expired state if necessary."""
        with self._lock:
            if request_id not in self._requests:
                raise KeyError(f"Approval request '{request_id}' not found.")
            req = self._requests[request_id]
            if req.is_expired and req.status == ApprovalStatus.PENDING:
                req.status = ApprovalStatus.EXPIRED
            return req

    def approve(
        self,
        request_id: str,
        decided_by: str = "human_operator",
        reason: str = "Authorized by human operator",
    ) -> ApprovalRequest:
        """Grants explicit human approval."""
        with self._lock:
            req = self.get_request(request_id)
            if req.status == ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError(f"Cannot approve expired request '{request_id}'.")
            if req.status != ApprovalStatus.PENDING:
                raise ApprovalError(f"Cannot approve request '{request_id}' with status '{req.status.value}'.")

            req.status = ApprovalStatus.APPROVED
            req.decided_at = time.time()
            req.decided_by = decided_by
            req.decision_reason = reason
            return req

    def reject(
        self,
        request_id: str,
        decided_by: str = "human_operator",
        reason: str = "Rejected by human operator",
    ) -> ApprovalRequest:
        """Rejects approval request."""
        with self._lock:
            req = self.get_request(request_id)
            if req.status != ApprovalStatus.PENDING:
                raise ApprovalError(f"Cannot reject request '{request_id}' with status '{req.status.value}'.")

            req.status = ApprovalStatus.REJECTED
            req.decided_at = time.time()
            req.decided_by = decided_by
            req.decision_reason = reason
            return req

    def cancel(self, request_id: str, reason: str = "Cancelled by requester") -> ApprovalRequest:
        """Cancels a pending approval request."""
        with self._lock:
            req = self.get_request(request_id)
            if req.status != ApprovalStatus.PENDING:
                raise ApprovalError(f"Cannot cancel request '{request_id}' with status '{req.status.value}'.")

            req.status = ApprovalStatus.CANCELLED
            req.decided_at = time.time()
            req.decision_reason = reason
            return req

    def list_pending(self, task_id: Optional[str] = None) -> List[ApprovalRequest]:
        """Lists active pending approval requests."""
        with self._lock:
            pending = []
            for req in self._requests.values():
                if req.is_pending and (task_id is None or req.task_id == task_id):
                    pending.append(req)
            return pending

    def list_all(self, task_id: Optional[str] = None) -> List[ApprovalRequest]:
        """Lists all approval requests."""
        with self._lock:
            return [req for req in self._requests.values() if task_id is None or req.task_id == task_id]
