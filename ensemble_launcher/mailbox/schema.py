"""What the mailbox holds, shared by clients, servers and the bridge: task states, ids, the
record readers get, and a bridge's claims and outcomes. Tasks and results are stored in their
wire format (`ensemble.encode_task`, `messages.encode_result_row`), so a backend only moves
bytes. Design: ``ideas/04-mailbox.md``.
"""

import enum
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class TaskState(str, enum.Enum):
    QUEUED = "queued"  # waiting for a bridge
    HELD = "held"  # waiting for its dependencies
    SUBMITTED = "submitted"  # sent to the cluster by a bridge
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"  # gave up after max_attempts (the node it ran on kept going away)


TERMINAL = frozenset({TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED, TaskState.LOST})


def new_task_id() -> str:
    """A new mailbox task id: a random UUID as 32 hex characters (fits a `task_id`)."""
    return uuid.uuid4().hex


@dataclass
class MailboxRecord:
    """A task as readers see it. ``meta`` / ``deep`` are its wire record (``deep`` only when
    asked for); ``success`` / ``result`` its result row once it is terminal."""

    id: str
    state: TaskState
    attempts: int = 0
    submitted_at: Optional[float] = None
    finished_at: Optional[float] = None
    after: List[str] = field(default_factory=list)
    meta: Optional[bytes] = None
    deep: Optional[bytes] = None
    success: Optional[bool] = None
    result: Optional[bytes] = None

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    def info(self) -> Dict[str, Any]:
        """The task's non-deep fields (``task_id``, ``nnodes``, ``ppn``, ...), from ``meta``."""
        if self.meta is None:
            return {}
        from ensemble_launcher.ensemble.ensemble import (
            META_FIELDS,
            decode_meta_array,
            meta_row_values,
        )

        return dict(zip(META_FIELDS, meta_row_values(decode_meta_array(self.meta), 0)))

    def task(self):
        """The full `Task` (needs ``deep``; uid all zeros)."""
        from ensemble_launcher.ensemble.ensemble import decode_task

        return decode_task(bytes(16), self.meta, self.deep)

    def to_result(self):
        """The task's `Result` (None until it has one)."""
        if self.result is None:
            return None
        from ensemble_launcher.comm.messages import decode_result_row

        return decode_result_row(bool(self.success), self.result)


@dataclass(frozen=True)
class Claim:
    """A task taken by a bridge: it stays this bridge's until `complete` or `release`."""

    id: str
    entry: str  # the work-queue entry that handed it out (acked on complete / release)
    meta: bytes
    deep: bytes
    attempts: int  # submits before this one
    fmt: str  # TASK_FORMAT of the producer


@dataclass(frozen=True)
class Outcome:
    """How a claimed task ended: ``state`` is DONE, FAILED or LOST; ``success`` / ``payload``
    its result row (`encode_result_row`)."""

    claim: Claim
    state: TaskState
    success: bool
    payload: bytes
