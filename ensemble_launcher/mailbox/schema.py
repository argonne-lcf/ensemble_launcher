"""What the mailbox holds, shared by clients, servers and the bridge: task states, ids, what
readers get, and a bridge's claims and result chunks.

The unit is the batch: every put is the frames of one `TaskUpdate`, stored as they are, and
its results are stored as the `IResultBatch` rows they came back in
(`messages.encode_result_row` payloads), appended per batch. Neither the mailbox nor the
bridge decodes a task or a result. A batch's id is 16 random bytes as 32 hex characters
(`new_batch_id`); a task is ``(batch, row)``, its row in that TaskUpdate. Design:
``ideas/04-mailbox.md``.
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
    """A batch as `status` reads it: its size, how many of its tasks are in each state (they
    sum to ``n``), when it was put and finished, the batches it waits for, and ``error``: why
    its tasks failed without running (a dependency did not succeed, a format mismatch)."""

    id: str
    n: int
    counts: Dict[TaskState, int]
    submitted_at: Optional[float] = None
    finished_at: Optional[float] = None
    after: List[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def finished(self) -> bool:
        return sum(self.counts.get(s, 0) for s in TERMINAL) >= self.n

    def summary(self) -> str:
        """``15 tasks: 2 queued, 4 submitted, 9 done`` (states in a fixed order, zeros left out)."""
        parts = [f"{self.counts[s]} {s.value}" for s in TaskState if self.counts.get(s, 0)]
        return f"{self.n} tasks: " + (", ".join(parts) if parts else "none")


@dataclass
class BatchResults:
    """Rows of one batch as `results` reads them: per row its state and attempts, and the
    result rows stored for them, as columns (``payload`` + ``offsets``: the result of
    ``rows[i]`` is ``payload[offsets[pos[i]] : offsets[pos[i] + 1]]``, ``pos[i]`` -1 when the
    row has none). A row finished without a result row when it never ran (cancelled, a
    dependency failed, lost); `result` then builds one from its state."""

    batch: str
    rows: np.ndarray  # int64, the rows read, in the order asked
    states: np.ndarray  # uint8 state codes (STATE_CODE), aligned with rows
    attempts: np.ndarray  # uint8, aligned with rows
    pos: np.ndarray  # int64, each row's result in payload / offsets (-1: none)
    payload: bytes
    offsets: np.ndarray  # int64, len(stored results) + 1, from 0
    error: Optional[str] = None  # the batch's error

    def __len__(self) -> int:
        return len(self.rows)

    def state(self, i: int) -> TaskState:
        """The state of ``rows[i]``."""
        return CODE_STATE[int(self.states[i])]

    def result(self, i: int):
        """The `Result` of ``rows[i]`` (None while it is not finished)."""
        from ensemble_launcher.comm.messages import Result, decode_result_row

        state = self.state(i)
        if state not in TERMINAL:
            return None
        k = int(self.pos[i])
        if k >= 0:
            data = self.payload[int(self.offsets[k]) : int(self.offsets[k + 1])]
            return decode_result_row(state == TaskState.DONE, data)
        if state == TaskState.CANCELLED:
            why = "cancelled"
        elif state == TaskState.LOST:
            why = f"lost after {int(self.attempts[i])} attempt(s)"
        else:
            why = self.error or state.value
        return Result(task_id=f"{self.batch}:{int(self.rows[i])}", success=False, exception=why)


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
class ResultChunk:
    """Results of one batch that came back to a bridge, as it got them: ``rows``, their
    states (``states``: one `STATE_CODE` byte per row, DONE or FAILED) and their result rows
    as a column (``payload``, ``offsets``: len(rows) + 1 int64, from 0). ``acks``: the
    work-queue entries with nothing left out once these are stored."""

    batch: str
    rows: np.ndarray  # int64
    states: bytes
    payload: bytes
    offsets: np.ndarray
    acks: List[str] = field(default_factory=list)

    def select(self, lo: int, hi: int, acks: List[str]) -> "ResultChunk":
        """Rows ``lo .. hi-1`` as a chunk of their own, with ``acks``."""
        start, end = int(self.offsets[lo]), int(self.offsets[hi])
        return ResultChunk(self.batch, self.rows[lo:hi], self.states[lo:hi],
                           self.payload[start:end], self.offsets[lo : hi + 1] - start, acks)  # fmt: skip

    @staticmethod
    def concat(chunks: List["ResultChunk"]) -> "ResultChunk":
        """Chunks of one batch as one (rows in order given)."""
        if len(chunks) == 1:
            return chunks[0]
        offs, base = [np.zeros(1, dtype=np.int64)], 0
        for c in chunks:
            offs.append(c.offsets[1:] + base)
            base += int(c.offsets[-1])
        return ResultChunk(chunks[0].batch, np.concatenate([c.rows for c in chunks]),
                           b"".join(c.states for c in chunks),
                           b"".join(c.payload for c in chunks), np.concatenate(offs),
                           [a for c in chunks for a in c.acks])  # fmt: skip


def info_dict(meta_values: tuple) -> Dict[str, Any]:
    """``{field: value}`` of a task's metadata record (``task_id``, ``nnodes``, ...)."""
    from ensemble_launcher.ensemble.ensemble import META_FIELDS

    return dict(zip(META_FIELDS, meta_values))
