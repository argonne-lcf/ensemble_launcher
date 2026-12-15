"""What the mailbox holds, shared by clients, servers and the bridge: task states, ids, the
record readers get, and a bridge's claims and outcomes.

Tasks are stored as the frames of the `TaskUpdate` they were put in, one per put (a batch),
and results as the `IResultBatch` row they came back in (`messages.encode_result_row`), so
neither the mailbox nor the bridge decodes a task or a result. A task's id is its
`Task.uid`, as 32 hex characters. Design: ``ideas/04-mailbox.md``.
"""

import enum
import os
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional

import numpy as np


class TaskState(str, enum.Enum):
    NEW = "new"  # being created: never stored, only the `from` of a task's first move
    HELD = "held"  # its batch waits for its dependencies
    QUEUED = "queued"  # waiting for a bridge
    SUBMITTED = "submitted"  # sent to the cluster by a bridge
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"  # gave up after max_attempts (the node it ran on kept going away)


TERMINAL = frozenset({TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED, TaskState.LOST})

# A state as stored: one byte per task in its batch's state array. 0 is "no task".
STATE_CODE: Dict[TaskState, int] = {s: i for i, s in enumerate(TaskState)}
CODE_STATE: Dict[int, TaskState] = {i: s for s, i in STATE_CODE.items()}
assert max(STATE_CODE.values()) < 16

_S = TaskState
# The task state machine: from -> the states a task may move to. The only definition of a
# legal move; the Redis backend's move script is generated from it. Terminal states have no
# entry: they are final. A batch asked to be queued goes through `check_dependencies`: it
# lands in `held` while a dep is unfinished and in `failed` if one did not succeed.
TRANSITIONS: Dict[TaskState, FrozenSet[TaskState]] = {
    _S.NEW: frozenset({_S.QUEUED, _S.HELD, _S.FAILED}),  # created (through check_dependencies)
    _S.HELD: frozenset(
        {_S.QUEUED, _S.FAILED, _S.CANCELLED}  # deps done / dep failed / cancel
        | {_S.HELD}  # a dep finished, another is still running: nothing changes
    ),
    _S.QUEUED: frozenset(
        {_S.SUBMITTED, _S.CANCELLED}  # take (sent right after) / cancel
        | {_S.FAILED, _S.LOST}  # refused at take: format mismatch / attempts used up
    ),
    _S.SUBMITTED: frozenset(
        {_S.SUBMITTED}  # reclaim of a dead bridge's entry: sent again
        | {_S.QUEUED}  # release
        | {_S.DONE, _S.FAILED, _S.LOST}  # complete (or refused at a reclaim's take)
    ),
}


def new_batch_id() -> str:
    """A new batch id: 16 random bytes as 32 hex characters, made like a `Task.uid` (the
    mailbox keeps both raw)."""
    return os.urandom(16).hex()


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
    """A task as readers see it: where it is (``batch``, ``row`` in the batch's TaskUpdate),
    its state, and its result row (``success`` / ``result``) once it is terminal. The task
    itself: `MailboxClient.task` / `task_info`."""

    id: str
    batch: str
    row: int
    state: TaskState
    attempts: int = 0
    submitted_at: Optional[float] = None
    finished_at: Optional[float] = None
    after: List[str] = field(default_factory=list)  # the batch's dependencies
    success: Optional[bool] = None
    result: Optional[bytes] = None
    error: Optional[str] = None  # why it failed without running (cancelled, a dep failed)

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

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
    """A work-queue entry taken by a bridge: its rows that just moved to ``submitted``, to be
    sent at once. It stays this bridge's until every row is completed or released."""

    entry: str  # the work-queue entry (acked once none of its rows is out any more)
    batch: str
    frames: List[bytes]  # the batch's TaskUpdate, as put
    rows: Optional[np.ndarray]  # rows to send; None: all ``n`` (send ``frames`` as they are)
    n: int  # tasks in the batch

    def frames_to_send(self) -> List[bytes]:
        """``frames``, or only ``rows`` of them (`TaskUpdate.select`: no task is decoded)."""
        if self.rows is None:
            return self.frames
        from ensemble_launcher.comm.messages import TaskUpdate

        return TaskUpdate.from_byte_array(self.frames).select(self.rows).to_byte_array()

    def uids(self) -> List[bytes]:
        """The uids of the rows to send, in order."""
        col = self.frames[2]  # TaskUpdate frames: header, record, uids, ...
        rows = range(self.n) if self.rows is None else self.rows
        return [bytes(col[r * 16 : r * 16 + 16]) for r in rows]


@dataclass(frozen=True)
class Outcome:
    """How one submitted task ended: ``state`` DONE, FAILED or LOST; ``success`` /
    ``payload`` its result row as it came back. ``entry``: set on the last outcome of an
    entry, so the entry is acked with it."""

    batch: str
    row: int
    state: TaskState
    success: bool
    payload: bytes
    entry: Optional[str] = None


def info_dict(meta_values: tuple) -> Dict[str, Any]:
    """``{field: value}`` of a task's metadata record (``task_id``, ``nnodes``, ...)."""
    from ensemble_launcher.ensemble.ensemble import META_FIELDS

    return dict(zip(META_FIELDS, meta_values))
