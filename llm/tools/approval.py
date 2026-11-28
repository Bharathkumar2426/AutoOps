"""approval.py - Human-in-the-Loop Tool Approval Safety Framework.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- ApprovalStatus: Explicit tracking of authorization states (NOT_REQUIRED, PENDING, APPROVED, DENIED).
- ApprovalRequest: Audit record for an action requiring human approval.
- ApprovalManager: Gatekeeper enforcing that sensitive tools cannot execute without explicit authorization.
- Exceptions: ApprovalRequiredError, ApprovalDeniedError.

Safety Policies:
- An approval-required tool MUST NOT execute before approval is granted.
- Denied requests are permanently blocked.
- All decisions are recorded in an audit trail.
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import enum
import time
import uuid


class ApprovalStatus(str, enum.Enum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


class ApprovalRequiredError(PermissionError):
    """Raised when an operation requires explicit human approval before execution."""
    def __init__(self, request_id: str, tool_name: str, arguments: Dict[str, Any]):
        msg = (
            f"Execution of tool '{tool_name}' requires human approval. "
            f"Approval request registered with ID: '{request_id}'."
        )
        super().__init__(msg)
        self.request_id = request_id
        self.tool_name = tool_name
        self.arguments = arguments


class ApprovalDeniedError(PermissionError):
    """Raised when an approved operation was explicitly denied by human operator."""
    def __init__(self, request_id: str, tool_name: str, reason: Optional[str] = None):
        msg = f"Execution of tool '{tool_name}' was DENIED. (Request ID: '{request_id}', Reason: {reason or 'None provided'})"
        super().__init__(msg)
        self.request_id = request_id
        self.tool_name = tool_name
        self.reason = reason


@dataclass
class ApprovalRecord:
    """Audit entry recording a human approval workflow."""
    request_id: str
    tool_name: str
    arguments: Dict[str, Any]
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    decision_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "status": self.status.value,
            "requested_at": self.requested_at,
            "resolved_at": self.resolved_at,
            "decision_reason": self.decision_reason
        }


class ApprovalManager:
    """
    Central gatekeeper managing human approval requests and authorization records.
    """

    def __init__(self):
        self._records: Dict[str, ApprovalRecord] = {}

    def create_request(self, tool_name: str, arguments: Dict[str, Any]) -> ApprovalRecord:
        """Creates and registers a new pending approval request."""
        request_id = str(uuid.uuid4())[:8]
        record = ApprovalRecord(
            request_id=request_id,
            tool_name=tool_name,
            arguments=arguments,
            status=ApprovalStatus.PENDING,
            requested_at=time.time()
        )
        self._records[request_id] = record
        return record

    def approve(self, request_id: str, reason: Optional[str] = None) -> ApprovalRecord:
        """Approves a pending request."""
        record = self.get_record(request_id)
        if record.status == ApprovalStatus.DENIED:
            raise ValueError(f"Cannot approve request '{request_id}' that was previously denied.")

        record.status = ApprovalStatus.APPROVED
        record.resolved_at = time.time()
        record.decision_reason = reason or "Approved by operator"
        return record

    def deny(self, request_id: str, reason: Optional[str] = None) -> ApprovalRecord:
        """Denies a pending request."""
        record = self.get_record(request_id)
        record.status = ApprovalStatus.DENIED
        record.resolved_at = time.time()
        record.decision_reason = reason or "Denied by operator"
        return record

    def get_record(self, request_id: str) -> ApprovalRecord:
        """Retrieves an approval record by ID."""
        if request_id not in self._records:
            raise KeyError(f"Approval request '{request_id}' not found.")
        return self._records[request_id]

    def is_approved(self, request_id: str) -> bool:
        """Checks if a request has been explicitly approved."""
        if request_id not in self._records:
            return False
        return self._records[request_id].status == ApprovalStatus.APPROVED

    def list_pending_requests(self) -> List[ApprovalRecord]:
        """Returns all approval requests currently in PENDING state."""
        return [r for r in self._records.values() if r.status == ApprovalStatus.PENDING]
