"""The mailbox client contract. The mailbox is a durable queue of tasks in front of a cluster
node, kept by a server (Redis); a `MailboxClient` is how a process talks to it.

Producers (the CLI) `put` tasks and read them back (`status`, `wait`, `list`); a
`MailboxBridge` `take`s them, sends them to the cluster and `complete`s them.

Every put is one batch: the frames of one `TaskUpdate` (`TaskUpdate.to_byte_array`), stored
as they are and sent as they are. A task's id is its `Task.uid` in hex; a task is also
``(batch, row)``, its row in that TaskUpdate.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

from ensemble_launcher.mailbox.schema import (
    BatchInfo,
    Claim,
    MailboxRecord,
    Outcome,
    TaskState,
    new_batch_id,
)


class MailboxClient(ABC):
    """A client of the mailbox: the durable task queue, kept by a server (Redis), between
    short-lived producers and long-lived bridges. Each method is a request to that server;
    the client itself holds no tasks, so any number of clients see the same mailbox.

    Delivery is at-least-once: a task runs again if its bridge dies before completing it."""

    # producers
    @abstractmethod
    def put(self, frames: Sequence[bytes], batch: str, after: Sequence[str] = ()) -> List[str]:
        """Store one batch: ``frames`` of a `TaskUpdate`, under id ``batch``
        (`new_batch_id`). Its tasks are ``queued`` (``held`` while any task in ``after`` is
        unfinished; ``failed`` if one did not succeed). ``after`` names tasks already in the
        mailbox (an unknown one: `KeyError`, nothing written). Returns the task ids (uid
        hex, row order) once durable. A batch id in use: `ValueError`."""

    def put_tasks(self, tasks, after: Sequence[str] = (),
                  batch: Optional[str] = None) -> Tuple[str, List[str]]:  # fmt: skip
        """`put` ``tasks`` (`Task`s) as one batch: ``(batch id, task ids)``."""
        from ensemble_launcher.comm.messages import TaskUpdate

        batch = batch or new_batch_id()
        return batch, self.put(TaskUpdate.from_tasks(tasks).to_byte_array(), batch, after)

    @abstractmethod
    def cancel(self, ids: Sequence[str]) -> List[bool]:
        """Cancel tasks not sent to the cluster yet (``queued`` / ``held``); False for any
        already submitted, finished, or unknown."""

    # readers
    @abstractmethod
    def status(self, ids: Sequence[str], with_task: bool = False) -> List[Optional[MailboxRecord]]:
        """Current records (None: unknown or expired); ``result`` only if ``with_task``.
        Never blocks."""

    @abstractmethod
    def wait(
        self, ids: Sequence[str], timeout: Optional[float] = None
    ) -> List[Optional[MailboxRecord]]:
        """Block until every task is terminal or ``timeout`` passes; the records, results
        included (check ``record.terminal`` for a timeout)."""

    @abstractmethod
    def list(self, state: Optional[TaskState] = None, limit: int = 100) -> List[MailboxRecord]:
        """The newest ``limit`` records, optionally only in ``state``."""

    @abstractmethod
    def task_info(self, records: Sequence[Optional[MailboxRecord]]) -> List[Dict]:
        """Each record's task fields (``task_id``, ``nnodes``, ``ppn``, ...; no deep ones);
        ``{}`` for None or a task no longer stored."""

    @abstractmethod
    def task(self, id: str):
        """The full `Task` (None: unknown or no longer stored)."""

    # batches
    @abstractmethod
    def batch_status(self, batch: str) -> Optional[BatchInfo]:
        """The batch's size and per-state counts (None: unknown or expired). Never blocks."""

    @abstractmethod
    def batch_tasks(self, batch: str, state: Optional[TaskState] = None, offset: int = 0,
                    limit: Optional[int] = None) -> List[Tuple[str, TaskState]]:  # fmt: skip
        """``(task id, state)`` of the batch's tasks from row ``offset`` on, in row order,
        only those in ``state`` if given, at most ``limit``. Empty for an unknown batch."""

    @abstractmethod
    def wait_batch(self, batch: str, timeout: Optional[float] = None) -> Optional[BatchInfo]:
        """Block until every task of the batch is terminal or ``timeout`` passes; its
        status (check ``.finished`` for a timeout)."""

    @abstractmethod
    def cancel_batch(self, batch: str) -> Optional[Tuple[int, int]]:
        """Cancel the batch's tasks still ``queued`` / ``held``: ``(cancelled, n)``, or None
        if the batch is unknown."""

    # the bridge
    @abstractmethod
    def take(self, consumer: str, block_s: float, max_attempts: int) -> Optional[Claim]:
        """Take one work-queue entry and move its rows to ``submitted`` (one more attempt
        each), waiting up to ``block_s`` for one. Rows that already had ``max_attempts``
        become ``lost``, and every row ``failed`` if the batch was put with another
        `TASK_FORMAT`; an entry left with nothing to send is dropped and the next one taken.
        None if nothing came within ``block_s``."""

    @abstractmethod
    def complete(self, outcomes: Sequence[Outcome]) -> None:
        """Store results and terminal states, wake waiters, ack the entries named, and queue
        (or fail) batches whose dependencies are now finished. A task already terminal
        keeps its first result."""

    @abstractmethod
    def release(self, items: Sequence[Tuple[str, str, Sequence[int]]]) -> None:
        """``(entry, batch, rows)``: give submitted rows back without a result. They are
        ``queued`` again (as a new entry) and the entries are acked."""

    @abstractmethod
    def heartbeat(self, consumer: str, ttl_s: float) -> bool:
        """Mark ``consumer`` alive for ``ttl_s``. False if its previous beat had expired (it
        may have been counted dead and its entries taken)."""

    @abstractmethod
    def reclaim(self, consumer: str, max_attempts: int) -> List[Claim]:
        """Take over the entries of consumers that stopped beating (never a live one's), as
        `take` does."""

    @abstractmethod
    def close(self) -> None:
        """Release connections. Taken entries stay; `reclaim` finds them."""

    def __enter__(self) -> "MailboxClient":
        return self

    def __exit__(self, *_) -> None:
        self.close()
