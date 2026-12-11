"""The mailbox client contract. The mailbox is a durable queue of tasks in front of a
`ClusterClient`, kept by a server (Redis); a `MailboxClient` is how a process talks to it.

Producers (the CLI) `put` tasks and read them back (`status`, `wait`, `list`); a
`MailboxBridge` `take`s them, runs them on the cluster and `complete`s them.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

from ensemble_launcher.mailbox.schema import (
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
    ) -> List[str]:
        """Store ``(meta, deep)`` per task as ``queued`` (``held`` while any of its ``after``
        ids is unfinished; ``failed`` if one failed). Returns the ids once durable. ``ids``:
        ids made beforehand with `new_task_id` (e.g. to name output files), else new ones."""

    @abstractmethod
    def cancel(self, ids: Sequence[str]) -> List[bool]:
        """Cancel tasks still ``queued`` / ``held``; False for any already taken or done."""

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

    # the bridge
    @abstractmethod
    def take(self, consumer: str, n: int, block_s: float) -> List[Claim]:
        """Claim up to ``n`` queued tasks, waiting up to ``block_s`` when there are none."""

    @abstractmethod
    def mark_submitted(self, claims: Sequence[Claim]) -> None:
        """The claimed tasks were sent to the cluster: one more attempt. (`take` already
        made them ``submitted``, so a cancel can't slip in between.)"""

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
