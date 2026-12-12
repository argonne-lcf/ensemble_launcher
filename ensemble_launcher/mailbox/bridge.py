"""`MailboxBridge`: takes tasks from the mailbox (through a `MailboxClient`), runs them on the cluster through one
`ClusterClient`, and writes their results back. Design: ``ideas/04-mailbox.md`` section 7.

Threads: the bridge loop runs on the calling thread and does all mailbox I/O; the client keeps
its own loop thread. A future's done-callback (client thread) only puts it on a queue, so a
slow mailbox never delays the client's loop.
"""

import logging
import os
import queue
import socket
import threading
import time
import uuid
from concurrent.futures import CancelledError, Future
from functools import partial
from typing import Dict, List, Optional

from ensemble_launcher.comm.messages import Result, encode_result_row
from ensemble_launcher.ensemble.ensemble import TASK_FORMAT, decode_task
from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.schema import Claim, Outcome, TaskState

logger = logging.getLogger(__name__)

# The task never reached the node, or the node went away: run it again.
_REQUEUE = ("NodeConnectionLost", "SendFailed")


def _row(task_id: str, success: bool, data=None, exception: Optional[str] = None) -> tuple:
    return encode_result_row(Result(task_id=task_id, data=data, success=success,
                                    exception=exception))  # fmt: skip


class MailboxBridge:
    """Feeds one mailbox to one cluster node.

    Args:
        mailbox_client: the mailbox to serve (a client of its server).
        checkpoint_dir: the cluster's checkpoint dir (what `ClusterClient` reads).
        node_id:        node to submit to (``"global"``: the root).
        consumer:       this bridge's name in the mailbox; default ``{host}-{pid}``.
        max_inflight:   most tasks submitted and not yet finished.
        batch:          most tasks taken per `take`.
        heartbeat_s / dead_after_s: liveness beat period, and how long after the last beat
                        other bridges count this one dead and take its tasks.
        max_attempts:   submits per task before it is ``lost``.
        block_s:        how long one `take` waits for work while nothing is in flight.
        poll_s:         while tasks are in flight, how often to look for new ones (it
                        waits on finished results meanwhile, so those go out at once).
        client_kwargs:  passed to `ClusterClient` (``task_flush_interval`` defaults to 0:
                        each batch is sent as it is submitted).
    """

    def __init__(
        self,
        mailbox_client: MailboxClient,
        checkpoint_dir: str,
        node_id: str = "global",
        consumer: Optional[str] = None,
        max_inflight: int = 10000,
        batch: int = 1000,
        heartbeat_s: float = 10.0,
        dead_after_s: float = 30.0,
        max_attempts: int = 3,
        block_s: float = 1.0,
        poll_s: float = 0.01,
        **client_kwargs,
    ):
        if heartbeat_s >= dead_after_s:
            raise ValueError("heartbeat_s must be shorter than dead_after_s")
        self.mailbox_client = mailbox_client
        self.checkpoint_dir = checkpoint_dir
        self.node_id = node_id
        self._base_consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.consumer = self._base_consumer
        self.max_inflight = max_inflight
        self.batch = batch
        self.heartbeat_s = heartbeat_s
        self.dead_after_s = dead_after_s
        self.max_attempts = max_attempts
        self.block_s = block_s
        self.poll_s = poll_s
        # The bridge submits whole batches, so the client's buffer only adds latency.
        self._client_kwargs = {"task_flush_interval": 0.0, **client_kwargs}

        self._client = None
        self._stop = threading.Event()
        self._release_on_stop = True
        self._outcomes: "queue.SimpleQueue" = queue.SimpleQueue()
        self._inflight: Dict[bytes, Claim] = {}  # task uid -> claim (bridge thread only)
        self._gen = 0  # bumped when we were counted dead: older futures are ignored
        self._incarnation = 0
        self._to_complete: List[Outcome] = []  # written to the mailbox on the next flush
        self._to_release: List[Claim] = []
        self.started = threading.Event()

    # ------------------------------------------------------------------ lifecycle

    def run(self) -> None:
        """Serve until `stop()`. Blocking."""
        from ensemble_launcher.orchestrator.cluster_client import ClusterClient

        self.mailbox_client.heartbeat(
            self.consumer, self.dead_after_s
        )  # before anyone can reclaim us
        self._client = ClusterClient(self.checkpoint_dir, node_id=self.node_id,
                                     **self._client_kwargs)  # fmt: skip
        self._client.start()
        logger.info(f"Bridge {self.consumer} serving {self.node_id}")
        next_beat = next_reclaim = 0.0
        backoff = 0.5
        self.started.set()
        try:
            while not self._stop.is_set():
                try:
                    now = time.monotonic()
                    if now >= next_beat:
                        self._beat()
                        next_beat = now + self.heartbeat_s
                    if now >= next_reclaim:
                        self._submit(self.mailbox_client.reclaim(self.consumer))
                        next_reclaim = now + self.dead_after_s
                    # Get work, wait at most once, then write what finished.
                    room = self.max_inflight - len(self._inflight)
                    busy = bool(self._inflight)
                    if room > 0:
                        # Idle: block in Redis (a new task wakes it at once). Busy: don't --
                        # a result would wait out the block, and a BLOCK timeout returns
                        # only on Redis's 100 ms timer tick. Wait on our own result queue
                        # instead, which wakes on a result; look for new tasks every poll_s.
                        claims = self.mailbox_client.take(
                            self.consumer, min(self.batch, room), 0.0 if busy else self.block_s
                        )
                        self._submit(claims)
                        wait = self.poll_s if busy and not claims else 0.0
                    else:
                        wait = self.block_s  # full: only a result can make room
                    self._drain(block=wait)
                    self._flush()
                    backoff = 0.5
                except Exception as e:
                    if self._stop.is_set():
                        break
                    logger.warning(f"Bridge {self.consumer}: {e!r}; retrying in {backoff:.1f}s")
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 10.0)
        finally:
            self._shutdown()

    def stop(self, release: bool = True) -> None:
        """Stop serving. With ``release``, unfinished tasks go back to the queue; without it
        they stay claimed (what a crash leaves; for tests)."""
        self._release_on_stop = release
        self._stop.set()

    def _shutdown(self) -> None:
        try:
            if self._release_on_stop:
                self._drain()
                self._to_release.extend(self._inflight.values())
                self._inflight.clear()
                for _ in range(3):
                    try:
                        self._flush()
                        break
                    except Exception as e:
                        logger.warning(f"Bridge {self.consumer}: final flush failed: {e!r}")
                        time.sleep(0.5)
        finally:
            if self._client is not None:
                self._client.teardown()
            logger.info(f"Bridge {self.consumer} stopped")

    # ------------------------------------------------------------------ steps

    def _beat(self) -> None:
        if self.mailbox_client.heartbeat(self.consumer, self.dead_after_s):
            return
        # Our beat had expired: others may have taken our tasks and run them. Forget them
        # (their results would race the new owner's) and come back as a new consumer.
        logger.warning(f"Bridge {self.consumer} was counted dead; dropping "
                       f"{len(self._inflight)} in-flight tasks")  # fmt: skip
        self._gen += 1
        self._inflight.clear()
        self._to_complete.clear()
        self._to_release.clear()
        self._incarnation += 1
        self.consumer = f"{self._base_consumer}-{self._incarnation}"
        self.mailbox_client.heartbeat(self.consumer, self.dead_after_s)

    def _submit(self, claims: List[Claim]) -> None:
        if not claims:
            return
        runnable, tasks = [], []
        for c in claims:
            if c.fmt != TASK_FORMAT:
                self._to_complete.append(Outcome(c, TaskState.FAILED, *_row(
                    c.id, False, exception=f"task format mismatch: {c.fmt!r} != {TASK_FORMAT!r}")))  # fmt: skip
                continue
            if c.attempts >= self.max_attempts:
                self._to_complete.append(Outcome(c, TaskState.LOST, *_row(
                    c.id, False, exception=f"lost after {c.attempts} attempt(s)")))  # fmt: skip
                continue
            try:
                task = decode_task(uuid.uuid4().bytes, c.meta, c.deep)
            except Exception as e:
                self._to_complete.append(Outcome(c, TaskState.FAILED, *_row(
                    c.id, False, exception=f"could not decode the task: {e!r}")))  # fmt: skip
                continue
            runnable.append(c)
            tasks.append(task)
        if runnable:
            # Only what is still ours goes out: a task cancelled since it was taken is
            # refused here, and its claim is already dropped.
            ok = self.mailbox_client.mark_submitted(runnable)
            runnable = [c for c, go in zip(runnable, ok) if go]
            tasks = [t for t, go in zip(tasks, ok) if go]
            if not runnable:
                return
            futures = self._client.submit_batch(tasks)
            for c, t, f in zip(runnable, tasks, futures):
                self._inflight[t.uid] = c
                f.add_done_callback(partial(self._on_done, self._gen, t.uid))

    def _on_done(self, gen: int, uid: bytes, fut: Future) -> None:
        self._outcomes.put((gen, uid, fut))  # client thread: nothing else here

    def _drain(self, block: float = 0.0) -> None:
        """Turn finished futures into outcomes (written by `_flush`)."""
        first = True
        while True:
            try:
                if first and block > 0:
                    gen, uid, fut = self._outcomes.get(timeout=block)
                else:
                    gen, uid, fut = self._outcomes.get_nowait()
            except queue.Empty:
                return
            first = False
            if gen != self._gen:
                continue
            claim = self._inflight.pop(uid, None)
            if claim is None:
                continue
            try:
                exc = fut.exception()
            except CancelledError as e:
                exc = e
            if exc is None:
                self._to_complete.append(Outcome(claim, TaskState.DONE,
                                                 *_row(claim.id, True, data=fut.result())))  # fmt: skip
            elif type(exc).__name__ in _REQUEUE or isinstance(exc, CancelledError):
                if claim.attempts + 1 >= self.max_attempts:
                    self._to_complete.append(Outcome(claim, TaskState.LOST, *_row(
                        claim.id, False, exception=f"{exc} (gave up after "
                                                   f"{claim.attempts + 1} attempt(s))")))  # fmt: skip
                else:
                    self._to_release.append(claim)
            else:
                self._to_complete.append(Outcome(claim, TaskState.FAILED,
                                                 *_row(claim.id, False, exception=str(exc))))  # fmt: skip

    def _flush(self) -> None:
        """Write pending outcomes / releases; on a mailbox error they stay for the next try."""
        if self._to_complete:
            self.mailbox_client.complete(self._to_complete)
            self._to_complete = []
        if self._to_release:
            self.mailbox_client.release(self._to_release)
            self._to_release = []
