"""What the mailbox holds, shared by clients, servers and the bridge: task states, ids, the
record readers get, and a bridge's claims and outcomes. Tasks and results are stored in their
wire format (`ensemble.encode_task`, `messages.encode_result_row`), so a backend only moves
bytes. Design: ``ideas/04-mailbox.md``.
"""

import enum
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional


class TaskState(str, enum.Enum):
    NEW = "new"  # being created: never stored, only the `from` of a task's first move
    QUEUED = "queued"  # waiting for a bridge
    HELD = "held"  # waiting for its dependencies
    CLAIMED = "claimed"  # taken by a bridge, not sent to the cluster yet
    SUBMITTED = "submitted"  # sent to the cluster by a bridge
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"  # gave up after max_attempts (the node it ran on kept going away)


TERMINAL = frozenset({TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED, TaskState.LOST})

_S = TaskState
# The task state machine: from -> the states a task may move to. The only definition of a
# legal move; the Redis backend's move script is generated from it. Terminal states have no
# entry: they are final. A move to `queued` goes through `check_dependencies`: it lands in
# `held` while a dep is unfinished and in `failed` if one did not succeed.
TRANSITIONS: Dict[TaskState, FrozenSet[TaskState]] = {
    _S.NEW: frozenset({_S.QUEUED, _S.HELD, _S.FAILED}),  # created (through check_dependencies)
    _S.HELD: frozenset(
        {_S.QUEUED, _S.FAILED, _S.CANCELLED}  # deps done / dep failed / cancel
        | {_S.HELD}  # a dep finished, another is still running: nothing changes
    ),
    _S.QUEUED: frozenset(
        {_S.CLAIMED, _S.CANCELLED}  # take / cancel
        | {_S.DONE, _S.FAILED, _S.LOST}  # a released task its node finished anyway
    ),
    _S.CLAIMED: frozenset(
        {_S.SUBMITTED}  # mark_submitted: sent to the cluster
        | {_S.CLAIMED}  # reclaim of a dead bridge's claim: nothing changes
        | {_S.QUEUED, _S.CANCELLED}  # release / cancel (it hasn't been sent yet)
        | {_S.DONE, _S.FAILED, _S.LOST}  # rejected before sending (format, decode, attempts)
    ),
    _S.SUBMITTED: frozenset(
        {_S.CLAIMED}  # reclaim: a new bridge will send it again
        | {_S.QUEUED}  # release
        | {_S.DONE, _S.FAILED, _S.LOST}  # complete
    ),
}


def new_task_id() -> str:
    """A new mailbox task id: a random UUID as 32 hex characters (fits a `task_id`)."""
    return uuid.uuid4().hex


def batch_task_ids(batch: str, n: int) -> List[str]:
    """The ids of a batch's ``n`` tasks, in order: ``{batch}-{i}``. A batch stores no id list;
    its members follow from its id and size."""
    return [f"{batch}-{i}" for i in range(n)]


@dataclass
class BatchInfo:
    """A batch as `batch_status` reads it: its size and how many of its tasks are in each
    state (they sum to ``n``)."""

    id: str
    n: int
    counts: Dict[TaskState, int]
    submitted_at: Optional[float] = None

    @property
    def finished(self) -> bool:
        return sum(self.counts.get(s, 0) for s in TERMINAL) >= self.n

    def summary(self) -> str:
        """``15 tasks: 2 queued, 4 submitted, 9 done`` (states in a fixed order, zeros left out)."""
        parts = [f"{self.counts[s]} {s.value}" for s in TaskState if self.counts.get(s, 0)]
        return f"{self.n} tasks: " + (", ".join(parts) if parts else "none")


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
    batch: Optional[str] = None
    error: Optional[str] = None  # why it failed without running (cancelled, a dep failed)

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
        from ensemble_launcher.comm.messages import Result, decode_result_row

        if self.result is None:
            if self.error is None:
                return None
            return Result(task_id=self.id, success=False, exception=self.error)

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
