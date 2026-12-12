"""The mailbox client contract. The mailbox is a durable queue of tasks in front of a
`ClusterClient`, kept by a server (Redis); a `MailboxClient` is how a process talks to it.

Producers (the CLI) `put` tasks and read them back (`status`, `wait`, `list`); a
`MailboxBridge` `take`s them, runs them on the cluster and `complete`s them.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

from ensemble_launcher.mailbox.schema import (
    BatchInfo,
    Claim,
    MailboxRecord,
    Outcome,
    TaskState,
)


class MailboxClient(ABC):
    """A client of the mailbox: the durable task queue, kept by a server (Redis), between
    short-lived producers and long-lived bridges. Each method is a request to that server;
    the client itself holds no tasks, so any number of clients see the same mailbox.

    Delivery is at-least-once: a task runs again if its bridge dies before completing it."""

    # producers
    @abstractmethod
    def put(
        self,
        tasks: Sequence[Tuple[bytes, bytes]],
        after: Optional[Sequence[Sequence[str]]] = None,
        ids: Optional[Sequence[str]] = None,
        batch: Optional[str] = None,
    ) -> List[str]:
        """Store ``(meta, deep)`` per task as ``queued`` (``held`` while any of its ``after``
        ids is unfinished; ``failed`` if one failed). ``after`` names tasks already in the
        mailbox, never tasks of this put (an unknown one: `KeyError`, nothing written).
        Returns the ids once durable. ``ids``:
        ids made beforehand with `new_task_id` (e.g. to name output files), else new ones.
        ``batch``: put the tasks as one batch with that id (`new_task_id`); their ids are then
        `batch_task_ids(batch, n)` (so not with ``ids``)."""

    @abstractmethod
    def cancel(self, ids: Sequence[str]) -> List[bool]:
        """Cancel tasks not sent to the cluster yet (``queued`` / ``held`` / ``claimed``);
        False for any already submitted or finished."""

    # readers
    @abstractmethod
    def status(self, ids: Sequence[str], with_task: bool = False) -> List[Optional[MailboxRecord]]:
        """Current records (None: unknown or expired); ``deep`` / ``result`` only if
        ``with_task``. Never blocks."""

    @abstractmethod
    def wait(
        self, ids: Sequence[str], timeout: Optional[float] = None
    ) -> List[Optional[MailboxRecord]]:
        """Block until every task is terminal or ``timeout`` passes; the records, results
        included (check ``record.terminal`` for a timeout)."""

    @abstractmethod
    def list(self, state: Optional[TaskState] = None, limit: int = 100) -> List[MailboxRecord]:
        """The newest ``limit`` records, optionally only in ``state``."""

    # batches
    @abstractmethod
    def batch_status(self, batch: str) -> Optional[BatchInfo]:
        """The batch's size and per-state counts (None: unknown or expired). Never blocks."""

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
    def take(self, consumer: str, n: int, block_s: float) -> List[Claim]:
        """Claim up to ``n`` queued tasks (``queued`` -> ``claimed``), waiting up to
        ``block_s`` when there are none."""

    @abstractmethod
    def mark_submitted(self, claims: Sequence[Claim]) -> List[bool]:
        """The claimed tasks are about to be sent to the cluster: ``claimed`` ->
        ``submitted``, one more attempt. Per claim, whether it may be sent: False for a task
        cancelled since it was taken (the claim is dropped; don't send it)."""

    @abstractmethod
    def complete(self, outcomes: Sequence[Outcome]) -> None:
        """Store results and terminal states, wake waiters, drop the claims, and queue (or
        fail) tasks whose dependencies are now finished."""

    @abstractmethod
    def release(self, claims: Sequence[Claim]) -> None:
        """Give claims back without a result: the tasks are ``queued`` again."""

    @abstractmethod
    def heartbeat(self, consumer: str, ttl_s: float) -> bool:
        """Mark ``consumer`` alive for ``ttl_s``. False if its previous beat had expired (it
        may have been counted dead and its claims taken)."""

    @abstractmethod
    def reclaim(self, consumer: str) -> List[Claim]:
        """Take over the claims of consumers that stopped beating (never a live one's)."""

    @abstractmethod
    def close(self) -> None:
        """Release connections. Claims stay; `reclaim` finds them."""

    def __enter__(self) -> "MailboxClient":
        return self

    def __exit__(self, *_) -> None:
        self.close()
