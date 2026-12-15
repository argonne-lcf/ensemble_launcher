"""`MailboxBridge`: takes batches of tasks from the mailbox (through a `MailboxClient`) and
sends them, as the `TaskUpdate` frames they were put as, to one cluster node; writes the
results back as the rows they come back in. Neither direction decodes a task or a result.
Design: ``ideas/04-mailbox.md`` section 7.

The node is reached through the connection of a `ClusterClient`, which is built only to find
the node and make that connection: it is never started, and none of its buffering, futures
or result decoding is used.

Threads:

- the caller's (`run`): heartbeat and reclaim timers, then `take` one entry, send it, repeat
- the result thread: received result batches, split per mailbox batch -> `complete`;
  peer loss -> `release`
- the loop thread: the connection (open, receive, send, peer events) on an asyncio loop

Mailbox I/O happens only on the first two, never on the loop.
"""

import asyncio
import hashlib
import logging
import os
import queue
import socket
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from ensemble_launcher.comm import blob
from ensemble_launcher.comm.messages import IResultBatch, Message
from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.schema import STATE_CODE, Claim, ResultChunk, TaskState

logger = logging.getLogger(__name__)

_LOST = object()  # result queue marker: the node went away
_UID = blob.UID_BYTES
_FRAME_UIDS = 2  # TaskUpdate frames: header, record, uids, meta, deep, deep offsets, deleted


class MailboxBridge:
    """Feeds one mailbox to one cluster node.

    Args:
        mailbox_client: the mailbox to serve (a client of its server).
        checkpoint_dir: the cluster's checkpoint dir (what `ClusterClient` reads).
        node_id:        node to send to (``"global"``: the root).
        consumer:       this bridge's name in the mailbox; default ``{host}-{pid}``.
        heartbeat_s / dead_after_s: liveness beat period, and how long after the last beat
                        other bridges count this one dead and take its entries.
        max_attempts:   sends per task before it is ``lost`` (below 256: kept in a byte).
        block_s:        how long one `take` waits for work.
        client_kwargs:  passed to `ClusterClient` (``checkpoint_timeout``, ``io_process``, ...).
    """

    def __init__(
        self,
        mailbox_client: MailboxClient,
        checkpoint_dir: str,
        node_id: str = "global",
        consumer: Optional[str] = None,
        heartbeat_s: float = 10.0,
        dead_after_s: float = 30.0,
        max_attempts: int = 3,
        block_s: float = 1.0,
        **client_kwargs,
    ):
        if heartbeat_s >= dead_after_s:
            raise ValueError("heartbeat_s must be shorter than dead_after_s")
        self.mailbox_client = mailbox_client
        self.checkpoint_dir = checkpoint_dir
        self.node_id = node_id
        self._base_consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.consumer = self._base_consumer
        self.heartbeat_s = heartbeat_s
        self.dead_after_s = dead_after_s
        self.max_attempts = max_attempts
        self.block_s = block_s
        self._client_kwargs = client_kwargs

        self._client = None
        self._conn = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._loop_stop: Optional[asyncio.Event] = None
        self._conn_ready = threading.Event()
        self._conn_error: Optional[BaseException] = None
        self._result_thread: Optional[threading.Thread] = None
        self._results: "queue.SimpleQueue" = queue.SimpleQueue()  # frames, or _LOST
        self._node_up = threading.Event()  # cleared while the node is known to be gone
        self._node_up.set()

        # What has been sent and not finished: guarded by _lock (main + result thread).
        self._lock = threading.Lock()
        self._inflight_uid: Dict[bytes, str] = {}  # task uid -> entry
        self._inflight_entry: Dict[
            str, Tuple[str, Dict[bytes, int]]
        ] = {}  # entry -> batch, {uid: row}

        self._stop = threading.Event()
        self._release_on_stop = True
        self._incarnation = 0
        self.dropped_results = 0  # results for tasks not in flight (see `_on_results`)
        self.nsends = 0  # messages sent to the node
        self.started = threading.Event()

    # ------------------------------------------------------------------ lifecycle

    def run(self) -> None:
        """Serve until `stop()`. Blocking."""
        from ensemble_launcher.orchestrator.cluster_client import ClusterClient

        self.mailbox_client.heartbeat(
            self.consumer, self.dead_after_s
        )  # before anyone can reclaim us
        try:
            self._client = ClusterClient(self.checkpoint_dir, node_id=self.node_id,
                                         **self._client_kwargs)  # fmt: skip
            self._conn = self._client.connection
            self._loop_thread = threading.Thread(target=asyncio.run, args=(self._io_main(),),
                                                 name="bridge-io", daemon=True)  # fmt: skip
            self._loop_thread.start()
            self._conn_ready.wait()
            if self._conn_error is not None:
                raise self._conn_error
            self._result_thread = threading.Thread(target=self._result_loop,
                                                   name="bridge-results", daemon=True)  # fmt: skip
            self._result_thread.start()
            logger.info(f"Bridge {self.consumer} serving {self._client.node_id}")
            self.started.set()
            self._serve()
        finally:
            self._shutdown()

    def stop(self, release: bool = True) -> None:
        """Stop serving. With ``release``, unfinished tasks go back to the queue; without it
        their entries stay taken (what a crash leaves; for tests)."""
        self._release_on_stop = release
        self._stop.set()

    def _serve(self) -> None:
        next_beat = next_reclaim = 0.0
        backoff = 0.5
        reclaimed: List[Claim] = []
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                if now >= next_beat:
                    self._beat()
                    next_beat = now + self.heartbeat_s
                if now >= next_reclaim:
                    reclaimed.extend(self.mailbox_client.reclaim(self.consumer,
                                                                 self.max_attempts))  # fmt: skip
                    next_reclaim = now + self.dead_after_s
                if not self._node_up.is_set():
                    # Sends would only fail and use up attempts: wait for the node.
                    self._node_up.wait(min(self.block_s, 1.0))
                    continue
                claim = reclaimed.pop(0) if reclaimed else self.mailbox_client.take(
                    self.consumer, self.block_s, self.max_attempts)  # fmt: skip
                if claim is not None:
                    self._send_claim(claim)
                backoff = 0.5
            except Exception as e:
                logger.warning(f"Bridge {self.consumer}: {e!r}; retrying in {backoff:.1f}s")
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 10.0)

    def _shutdown(self) -> None:
        try:
            if self._result_thread is not None:
                self._results.put(None)  # finish what is queued, then exit
                self._result_thread.join(timeout=30)
            # If this fails (mailbox unreachable), the tasks are not lost: once our heartbeat
            # expires, another bridge reclaims the entries.
            items = self._take_all_inflight()
            if self._release_on_stop and items:
                self.mailbox_client.release(items)
        finally:
            if self._loop is not None and self._loop_stop is not None:
                self._loop.call_soon_threadsafe(self._loop_stop.set)
            if self._loop_thread is not None:
                self._loop_thread.join(timeout=15)
            logger.info(f"Bridge {self.consumer} stopped")

    # ------------------------------------------------------------------ loop thread

    async def _io_main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._loop_stop = asyncio.Event()
        try:
            await self._conn.open()
        except BaseException as e:
            self._conn_error = e
            self._conn_ready.set()
            return
        self._conn_ready.set()
        loops = [asyncio.create_task(self._recv_loop())]
        if self._conn.peer_liveness:
            loops.append(asyncio.create_task(self._peer_loop()))
        try:
            await self._loop_stop.wait()
        finally:
            for t in loops:
                t.cancel()
            await asyncio.gather(*loops, return_exceptions=True)
            await self._conn.close()

    async def _recv_loop(self) -> None:
        while True:
            self._results.put(await self._conn.recv())

    async def _peer_loop(self) -> None:
        """Losing the node: whatever was sent can't come back. Release it, and don't send
        until the node is back."""
        while True:
            await self._conn.peer_lost.wait()
            self._node_up.clear()
            self._results.put(_LOST)
            logger.error(f"Bridge {self.consumer}: lost {self._client.node_id}")
            await self._conn.peer_connected.wait()
            self._node_up.set()
            logger.info(f"Bridge {self.consumer}: {self._client.node_id} is back")

    async def _send(self, frames: List[bytes], key: bytes) -> bool:
        """Send one message, retried on ACK timeout with the same ``key``, so the node takes
        it once."""
        attempts = self._client.send_retries if self._client.req_res else 1
        for attempt in range(attempts):
            if await self._conn.send(frames, timeout=self._client.send_timeout, key=key):
                return True
            logger.warning(f"Bridge {self.consumer}: send not acked "
                           f"(attempt {attempt + 1}/{attempts})")  # fmt: skip
        return False

    # ------------------------------------------------------------------ main thread

    def _beat(self) -> None:
        if self.mailbox_client.heartbeat(self.consumer, self.dead_after_s):
            return
        # Our beat had expired: others may have taken our entries and sent them again.
        # Forget them (results for them are dropped from now on) and come back as a new
        # consumer.
        with self._lock:
            n = len(self._inflight_uid)
            self._inflight_uid.clear()
            self._inflight_entry.clear()
        logger.warning(f"Bridge {self.consumer} was counted dead; dropping {n} in-flight tasks")
        self._incarnation += 1
        self.consumer = f"{self._base_consumer}-{self._incarnation}"
        self.mailbox_client.heartbeat(self.consumer, self.dead_after_s)

    def _send_claim(self, claim: Claim) -> None:
        frames = list(claim.frames_to_send())
        rows = range(claim.n) if claim.rows is None else [int(r) for r in claim.rows]
        # Every send gets fresh uids (the uids column is a frame of its own: nothing is
        # decoded). A resend under the original uids would be dropped by a node still
        # holding them from an earlier send (a reclaimed entry, a send that timed out but
        # got through), and its result would go to the earlier sender, never to us.
        fresh = os.urandom(_UID * len(rows))
        frames[_FRAME_UIDS] = fresh
        uids = [fresh[i : i + _UID] for i in range(0, len(fresh), _UID)]
        with self._lock:  # before sending: a result can come back before the ACK does
            self._inflight_entry[claim.entry] = (claim.batch, dict(zip(uids, rows)))
            for u in uids:
                self._inflight_uid[u] = claim.entry
        key = hashlib.blake2b(claim.entry.encode(), digest_size=16).digest()
        sent = asyncio.run_coroutine_threadsafe(self._send(frames, key), self._loop).result()
        self.nsends += 1
        if sent:
            return
        logger.error(f"Bridge {self.consumer}: {len(uids)} tasks not delivered; requeued")
        with self._lock:
            item = self._pop_entry(claim.entry)
        if item is not None:
            self.mailbox_client.release([item])

    # ------------------------------------------------------------------ result thread

    def _pop_entry(self, entry: str) -> Optional[Tuple[str, str, List[int]]]:
        """Forget an entry's in-flight tasks (under the lock): ``(entry, batch, rows)``."""
        got = self._inflight_entry.pop(entry, None)
        if got is None:
            return None
        batch, left = got
        for u in left:
            del self._inflight_uid[u]
        return entry, batch, list(left.values())

    def _take_all_inflight(self) -> List[Tuple[str, str, List[int]]]:
        with self._lock:
            return [self._pop_entry(e) for e in list(self._inflight_entry)]

    def _on_results(self, frames: list, chunks: List[ResultChunk]) -> None:
        """One received message -> a `ResultChunk` per mailbox batch it has rows of, its
        result rows selected as they are (nothing decoded). A result for a task not in
        flight is dropped: that only happens after this bridge was wrongly counted dead or
        released the task (a send that timed out but got through, results on the wire when
        the node was declared lost). The task runs again elsewhere: at-least-once."""
        msg: IResultBatch = Message.from_byte_array(frames[1:])  # frames[0]: the sender
        ok = np.frombuffer(bytes(msg._success), dtype=np.uint8)
        # batch -> ([indices in msg], [rows], [entries finished])
        parts: Dict[str, Tuple[List[int], List[int], List[str]]] = defaultdict(lambda: ([], [], []))
        with self._lock:
            for i, uid in enumerate(msg.uids()):
                entry = self._inflight_uid.pop(uid, None)
                if entry is None:
                    self.dropped_results += 1
                    continue
                batch, left = self._inflight_entry[entry]
                idx, rows, acks = parts[batch]
                idx.append(i)
                rows.append(left.pop(uid))
                if not left:
                    del self._inflight_entry[entry]
                    acks.append(entry)
        done, failed = STATE_CODE[TaskState.DONE], STATE_CODE[TaskState.FAILED]
        for batch, (idx, rows, acks) in parts.items():
            if len(idx) == msg.nresults:  # the whole message: no copy
                part = msg
            else:
                part = msg.select(idx)
            states = np.where(ok[idx] != 0, done, failed).astype(np.uint8).tobytes()
            chunks.append(ResultChunk(batch, np.asarray(rows, dtype=np.int64), states,
                                      bytes(part._payload),
                                      np.asarray(part._payload_off, dtype=np.int64), acks))  # fmt: skip

    def _result_loop(self) -> None:
        chunks: List[ResultChunk] = []
        releases: List[Tuple[str, str, List[int]]] = []
        done = False  # stop asked: write what is left, then exit
        backoff, failures = 0.5, 0
        while not done or chunks or releases:
            items = []
            if not done:
                try:
                    items.append(self._results.get(timeout=0.5))
                    while True:
                        items.append(self._results.get_nowait())
                except queue.Empty:
                    pass
            for it in items:
                if it is None:
                    done = True
                elif it is _LOST:
                    releases.extend(self._take_all_inflight())
                else:
                    self._on_results(it, chunks)
            try:
                if chunks:
                    self.mailbox_client.complete(chunks)
                    chunks = []
                if releases:
                    self.mailbox_client.release(releases)
                    releases = []
                backoff, failures = 0.5, 0
            except Exception as e:
                failures += 1
                if done and failures >= 3:
                    logger.error(f"Bridge {self.consumer}: giving up on {len(chunks)} result chunks "
                                 f"and {len(releases)} releases: {e!r}")  # fmt: skip
                    return
                logger.warning(f"Bridge {self.consumer}: writing results failed: {e!r}; "
                               f"retrying in {backoff:.1f}s")  # fmt: skip
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
