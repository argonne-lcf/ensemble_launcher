"""The mailbox client contract. The mailbox is a durable queue of tasks in front of a cluster
node, kept by a server (Redis); a `MailboxClient` is how a process talks to it.

Producers (the CLI) `put` batches and read them back (`status`, `wait`, `results`, `list`);
a `MailboxBridge` `take`s them, sends them to the cluster and `complete`s them.

Everything is a batch: every put is the frames of one `TaskUpdate`
(`TaskUpdate.to_byte_array`), stored as they are and sent as they are, under a batch id
(`new_batch_id`). A task is ``(batch, row)``, its row in that TaskUpdate; a batch of one task
is simply its batch id. Results are kept per batch, as the rows they came back in.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ensemble_launcher.mailbox.schema import (
    BatchInfo,
    BatchResults,
    Claim,
    ResultChunk,
    new_batch_id,
)


class MailboxClient(ABC):
    """A client of the mailbox: the durable task queue, kept by a server (Redis), between
    short-lived producers and long-lived bridges. Each method is a request to that server;
    the client itself holds no tasks, so any number of clients see the same mailbox.

    Delivery is at-least-once: a task runs again if its bridge dies before completing it."""

    # producers
    @abstractmethod
    def put(self, frames: Sequence[bytes], batch: str, after: Sequence[str] = ()) -> str:
        """Store one batch: ``frames`` of a `TaskUpdate`, under id ``batch``
        (`new_batch_id`). Its tasks are ``queued`` (``held`` while a batch in ``after`` is
        unfinished; ``failed`` if one did not succeed). ``after`` names batches already in
        the mailbox (an unknown one: `KeyError`, nothing written). Returns ``batch`` once
        durable. A batch id in use: `ValueError`."""

    def put_tasks(self, tasks, after: Sequence[str] = (), batch: Optional[str] = None) -> str:
        """`put` ``tasks`` (`Task`s) as one batch; its id."""
        from ensemble_launcher.comm.messages import TaskUpdate

        return self.put(TaskUpdate.from_tasks(tasks).to_byte_array(), batch or new_batch_id(),
                        after)  # fmt: skip

    @abstractmethod
    def cancel(self, batch: str, rows: Optional[Sequence[int]] = None) -> Optional[int]:
        """Cancel the batch's tasks (or only ``rows``) not sent to the cluster yet
        (``queued`` / ``held``): how many were. None if the batch is unknown."""

    # readers
    @abstractmethod
    def status(self, batch: str) -> Optional[BatchInfo]:
        """The batch's size, per-state counts, times and error (None: unknown or expired).
        Never blocks."""

    @abstractmethod
    def row_states(self, batch: str, rows: Optional[Sequence[int]] = None
                   ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:  # fmt: skip
        """``(rows, state codes, attempts)`` of the batch's rows (all, or ``rows``; out of
        range ones left out). None if the batch is unknown. Never blocks."""

    @abstractmethod
    def results(self, batch: str, rows: Optional[Sequence[int]] = None) -> Optional[BatchResults]:
        """The rows' states and results so far (all rows, or ``rows``). None if the batch
        is unknown. Never blocks."""

    @abstractmethod
    def wait(self, batch: str, timeout: Optional[float] = None) -> Optional[BatchInfo]:
        """Block until every task of the batch is terminal or ``timeout`` passes; its
        status (check ``.finished`` for a timeout; None: unknown)."""

    @abstractmethod
    def list(self, limit: int = 100) -> List[BatchInfo]:
        """The newest ``limit`` batches, newest first."""

    @abstractmethod
    def task_info(self, batch: str, rows: Sequence[int]) -> List[Dict]:
        """Each row's task fields (``task_id``, ``nnodes``, ``ppn``, ...; no deep ones);
        ``{}`` for a row no longer stored."""

    @abstractmethod
    def task(self, batch: str, row: int):
        """The full `Task` of ``(batch, row)`` (None: unknown or no longer stored)."""

    # the bridge
    @abstractmethod
    def take(self, consumer: str, block_s: float, max_attempts: int) -> Optional[Claim]:
        """Take one work-queue entry and move its rows to ``submitted`` (one more attempt
        each), waiting up to ``block_s`` for one. Rows that already had ``max_attempts``
        become ``lost``, and every row ``failed`` if the batch was put with another
        `TASK_FORMAT`; an entry left with nothing to send is dropped and the next one taken.
        None if nothing came within ``block_s``."""

    @abstractmethod
    def complete(self, results: Sequence[ResultChunk]) -> None:
        """Store results and terminal states, wake waiters, ack the entries named, and queue
        (or fail) batches whose dependencies are now settled. A task already terminal keeps
        its first result."""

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
