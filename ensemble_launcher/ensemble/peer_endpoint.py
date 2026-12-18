"""`_PeerEndpoint`: messages to and from peers over one connection, server or client.
Internal to the actor layer: users work with `Actor`, `ActorHandle` and `ActorPool`.

Both sides of an actor call use one: the `ActorHandle` (the caller) and the `Actor` (the
callee). The endpoint is the only code that knows which kind of connection it has:

- **Client connection**: one peer, known from the start (``default_peer``). Every frame
  received comes from it.
- **Server connection**: peers are whoever dialed in, keyed by the identity they send from
  (``"name:secret"``). A peer is known once it has sent something.

Who binds is the topology, not the role: *fan-in* is many handles dialing one actor's server,
*fan-out* is many actors dialing one handle's server. Either way, an actor replies to the
peer a request came from.

**Ready**: a peer is ready once the endpoint has heard anything from it. A client endpoint
says hello (a heartbeat) when it opens, and repeats it each tick until its peer answers; a
server endpoint answers a peer it hears from for the first time (or again, after losing it)
with a heartbeat at once. So whoever dialed learns the other side is up, in both topologies.

**Liveness** is symmetric: every ``heartbeat_interval`` each endpoint pings the peers it
tracks, and answers every ping with a pong, so how soon a side notices a dead peer depends
only on its own settings, not the peer's interval. A peer not heard from for
``heartbeat_timeout`` is lost; anything heard from it later makes it ready again. A server
endpoint stops pinging a lost peer (it may never come back, and a ROUTER can't reach an
identity that is gone); a client endpoint keeps pinging its one peer.

Wire format: each frame is ``cloudpickle.dumps((msg_id, data))``. A resend reuses the bytes
and the receiver drops a msg id it has seen. Heartbeats are never deduplicated and never
reach `recv`.
"""

import asyncio
import collections
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import cloudpickle

from ensemble_launcher.comm.pipe import ClientConnection, ServerConnection, decode_identity
from ensemble_launcher.ensemble.actor_errors import ActorLost, lost_info

_HEARTBEAT_SENTINEL = b"__ACTOR_HEARTBEAT__"  # a ping: answered with a pong
_PONG_SENTINEL = b"__ACTOR_PONG__"
# Output-queue priority of heartbeats: below every message (those use the send counter), so a
# backlog never delays them, and still unique (base + counter), so the queue never compares
# the rest of the tuple.
_HEARTBEAT_PRIORITY = -(2**62)
# After a failed send, wait this long before it is tried again (no hot loop on a peer that
# is gone).
_RESEND_DELAY = 0.05
# Without heartbeats, a client endpoint still repeats its hello this often until its peer
# answers.
_HELLO_INTERVAL = 1.0
_SEEN_MAX = 10000


def _is_sentinel(data: Any, sentinel: bytes) -> bool:
    return isinstance(data, bytes) and data == sentinel


class _PeerEndpoint:
    """See the module docstring. ``ready_timeout``: a peer waited for (`wait_ready`) that has
    not been heard from that long after the first wait is lost; ``None``: wait for ever.
    ``default_peer``: the peer a ``None`` peer means (a client endpoint's default is its one
    peer)."""

    def __init__(
        self,
        conn: Union[ServerConnection, ClientConnection],
        *,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
        ready_timeout: Optional[float] = None,
        default_peer: Optional[str] = None,
        logger=None,
    ):
        self._conn = conn
        self._is_server = isinstance(conn, ServerConnection)
        self._send_timeout = send_timeout
        self._send_retries = send_retries
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_timeout = heartbeat_timeout
        self._ready_timeout = ready_timeout
        # A client connection has one peer: its default peer, by default named after the
        # connection's remote. A server has none unless given.
        if default_peer is None and not self._is_server:
            if conn.remote_identity is not None:
                default_peer = f"{conn.remote_identity}:{conn.remote_secret_id_value}"
            else:
                default_peer = "peer"
        self._default_peer = default_peer
        self.logger = logger

        self.on_peer_ready: Optional[Callable[[str], None]] = None
        self.on_peer_lost: Optional[Callable[[str, str], None]] = None

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._outbox: Optional[asyncio.PriorityQueue] = None
        self._inbox: Optional[asyncio.Queue] = None
        self._send_counter = 0
        self._tasks: List[asyncio.Task] = []
        self._seen: collections.OrderedDict = collections.OrderedDict()

        self._tracked: Set[str] = set()  # pinged (server: heard from, not lost or forgotten)
        self._ready: Set[str] = set()
        self._forgotten: Set[str] = set()
        self._last_heard: Dict[str, float] = {}
        self._last_heard_any: float = 0.0
        self._lost_events: Dict[str, asyncio.Event] = {}
        self._lost_reasons: Dict[str, str] = {}
        self._ready_events: Dict[str, asyncio.Event] = {}
        self._ready_deadlines: Dict[str, asyncio.TimerHandle] = {}
        self._ready_changed = asyncio.Event()

    # ------------------------------ lifecycle ------------------------------ #

    @property
    def identity(self) -> str:
        return self._conn.identity

    @property
    def conn(self) -> Union[ServerConnection, ClientConnection]:
        return self._conn

    @property
    def default_peer(self) -> Optional[str]:
        return self._default_peer

    async def open(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._outbox = asyncio.PriorityQueue()
        self._inbox = asyncio.Queue()
        self._last_heard_any = self._loop.time()
        await self._conn.open()
        self._tasks = [
            asyncio.create_task(self._recv_loop()),
            asyncio.create_task(self._send_loop()),
            asyncio.create_task(self._heartbeat_loop()),
        ]
        if not self._is_server and self._default_peer not in self._forgotten:
            self._tracked.add(self._default_peer)
            self._queue_heartbeat(self._default_peer)  # hello

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        for handle in self._ready_deadlines.values():
            handle.cancel()
        await self._conn.close()

    # ------------------------------ messages ------------------------------- #

    def resolve_peer(self, peer: Optional[str]) -> str:
        """``peer``, or ``default_peer`` for ``None``. Raises ValueError if both are None, or
        (client endpoint) if ``peer`` is not its one peer."""
        if peer is None:
            peer = self._default_peer
        if peer is None:
            raise ValueError(
                f"{self.identity}: no peer given and no default peer (server connections "
                "need the peer named)"
            )
        if not self._is_server and peer != self._default_peer:
            raise ValueError(
                f"{self.identity}: a client connection has one peer ({self._default_peer!r}), "
                f"not {peer!r}"
            )
        return peer

    def send(self, peer: Optional[str], data: Any, msg_id: Optional[str] = None) -> str:
        """Queue ``data`` for ``peer`` (None: the default peer) and return its msg id. Sends
        are retried ``send_retries`` times, then again after a short delay, until they go
        through or the peer is lost (or forgotten)."""
        peer = self.resolve_peer(peer)
        msg_id = msg_id or uuid.uuid4().hex
        payload = cloudpickle.dumps((msg_id, data))
        self._outbox.put_nowait((self._send_counter, peer, payload))
        self._send_counter += 1
        return msg_id

    async def recv(self) -> Tuple[str, str, Any]:
        """The next message: ``(peer, msg_id, data)``."""
        return await self._inbox.get()

    async def flush(self, timeout: float) -> None:
        """Wait (at most ``timeout``) until everything queued has been sent or dropped."""
        try:
            await asyncio.wait_for(self._outbox.join(), timeout=timeout)
        except asyncio.TimeoutError:
            if self.logger is not None:
                self.logger.warning(f"flush: {self._outbox.qsize()} items still unsent")

    # ------------------------------ peers ---------------------------------- #

    @property
    def ready_peers(self) -> Set[str]:
        return self._ready

    def is_ready(self, peer: Optional[str] = None) -> bool:
        return self.resolve_peer(peer) in self._ready

    def is_lost(self, peer: Optional[str] = None) -> bool:
        ev = self._lost_events.get(self.resolve_peer(peer))
        return ev is not None and ev.is_set()

    def alive(self, peer: Optional[str] = None) -> bool:
        """Ready and not lost."""
        peer = self.resolve_peer(peer)
        return peer in self._ready and not self.is_lost(peer)

    def lost_reason(self, peer: Optional[str] = None) -> Optional[str]:
        """Why ``peer`` is lost, or None if it is not."""
        peer = self.resolve_peer(peer)
        return self._lost_reasons.get(peer) if self.is_lost(peer) else None

    def last_heard(self) -> float:
        """Loop time of the latest message from any peer (or of `open`)."""
        return self._last_heard_any

    async def wait_ready(self, peer: Optional[str] = None) -> None:
        """Return once ``peer`` is ready; raise `ActorLost` if it is lost first (with
        ``ready_timeout``: also when it has not been heard from in time)."""
        peer = self.resolve_peer(peer)
        if peer in self._ready:
            return
        ready = self._ready_events.setdefault(peer, asyncio.Event())
        lost = self._lost_events.setdefault(peer, asyncio.Event())
        self._start_ready_deadline(peer)
        if not lost.is_set():
            waiters = [asyncio.ensure_future(ready.wait()), asyncio.ensure_future(lost.wait())]
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waiters:
                    w.cancel()
        if peer not in self._ready:
            reason = self._lost_reasons.get(peer, "lost")
            raise ActorLost("wait_ready", peer, lost_info(reason))

    async def wait_for_ready(self, expected: int, timeout: Optional[float] = None) -> None:
        """Return once at least ``expected`` peers are ready."""

        async def _wait():
            while len(self._ready) < expected:
                ev = self._ready_changed
                await ev.wait()

        try:
            await asyncio.wait_for(_wait(), timeout=timeout)
        except asyncio.TimeoutError:
            if self.logger is not None:
                self.logger.error(f"only {len(self._ready)}/{expected} ready after {timeout}s")
            raise

    async def lost(self, peer: Optional[str] = None) -> str:
        """Return once ``peer`` is lost, with why."""
        peer = self.resolve_peer(peer)
        await self._lost_events.setdefault(peer, asyncio.Event()).wait()
        return self._lost_reasons.get(peer, "lost")

    def mark_lost(self, peer: str, reason: str = "lost") -> None:
        """Declare ``peer`` lost now (no-op if it already is)."""
        ev = self._lost_events.setdefault(peer, asyncio.Event())
        if ev.is_set():
            return
        ev.set()
        self._lost_reasons[peer] = reason
        if self.logger is not None:
            self.logger.warning(f"peer {peer} lost: {reason}")
        if self._is_server:
            self._tracked.discard(peer)
        self._set_not_ready(peer)
        if self.on_peer_lost is not None:
            self.on_peer_lost(peer, reason)

    def forget(self, peer: str) -> None:
        """Stop tracking ``peer`` for good: no more pings, nothing from it is taken. Whether
        and why it was lost is kept (``lost`` still answers)."""
        self._forgotten.add(peer)
        self._tracked.discard(peer)
        self._last_heard.pop(peer, None)
        deadline = self._ready_deadlines.pop(peer, None)
        if deadline is not None:
            deadline.cancel()
        self._set_not_ready(peer)
        self._ready_events.pop(peer, None)

    def _set_not_ready(self, peer: str) -> None:
        if peer in self._ready:
            self._ready.discard(peer)
            self._pulse_ready_changed()
        ev = self._ready_events.get(peer)
        if ev is not None:
            ev.clear()

    def _pulse_ready_changed(self) -> None:
        self._ready_changed.set()
        self._ready_changed = asyncio.Event()

    def _start_ready_deadline(self, peer: str) -> None:
        if self._ready_timeout is None or peer in self._ready_deadlines:
            return
        self._ready_deadlines[peer] = self._loop.call_later(
            self._ready_timeout, self._ready_deadline_passed, peer
        )

    def _ready_deadline_passed(self, peer: str) -> None:
        if peer not in self._ready and peer not in self._forgotten:
            self.mark_lost(peer, f"not ready after {self._ready_timeout}s")

    def _mark_heard(self, peer: str) -> None:
        now = self._loop.time()
        self._last_heard[peer] = now
        self._last_heard_any = now
        if peer in self._ready:
            return
        was_lost = self.is_lost(peer)
        if was_lost:
            self._lost_events[peer].clear()
            self._lost_reasons.pop(peer, None)
            if self.logger is not None:
                self.logger.info(f"peer {peer} answers again")
        deadline = self._ready_deadlines.get(peer)
        if deadline is not None:
            deadline.cancel()  # (kept: one deadline per peer, never restarted)
        self._tracked.add(peer)
        self._ready.add(peer)
        self._ready_events.setdefault(peer, asyncio.Event()).set()
        self._pulse_ready_changed()
        if self._is_server:
            self._queue_heartbeat(peer)  # let a peer that dialed in know we are here
        if self.on_peer_ready is not None:
            self.on_peer_ready(peer)

    # ------------------------------ loops ---------------------------------- #

    def _queue_heartbeat(self, peer: str, sentinel: bytes = _HEARTBEAT_SENTINEL) -> None:
        payload = cloudpickle.dumps((None, sentinel))
        self._outbox.put_nowait((_HEARTBEAT_PRIORITY + self._send_counter, peer, payload))
        self._send_counter += 1

    async def _heartbeat_loop(self) -> None:
        if self._heartbeat_interval is None:  # no liveness: only repeat the hello
            if self._is_server:
                return
            peer = self._default_peer
            while peer not in self._ready and peer in self._tracked:
                await asyncio.sleep(_HELLO_INTERVAL)
                if peer not in self._ready:
                    self._queue_heartbeat(peer)
            return
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            now = self._loop.time()
            for peer in list(self._tracked):
                heard = self._last_heard.get(peer)
                if (
                    heard is not None
                    and peer in self._ready
                    and now - heard > self._heartbeat_timeout
                ):
                    self.mark_lost(peer, f"no heartbeat for {self._heartbeat_timeout}s")
                if peer in self._tracked:
                    self._queue_heartbeat(peer)

    def _peer_of(self, frames) -> str:
        if not self._is_server:
            return self._default_peer
        return decode_identity(frames[0])[0]

    async def _recv_loop(self) -> None:
        while True:
            try:
                frames = await self._conn.recv()
                peer = self._peer_of(frames)
                if peer in self._forgotten:
                    continue
                self._mark_heard(peer)
                for frame in frames[1:]:
                    msg_id, data = cloudpickle.loads(frame)
                    if _is_sentinel(data, _HEARTBEAT_SENTINEL):
                        self._queue_heartbeat(peer, _PONG_SENTINEL)
                        continue
                    if _is_sentinel(data, _PONG_SENTINEL):
                        continue
                    if msg_id in self._seen:
                        continue
                    self._seen[msg_id] = None
                    if len(self._seen) > _SEEN_MAX:
                        self._seen.popitem(last=False)
                    self._inbox.put_nowait((peer, msg_id, data))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self.logger is not None:
                    self.logger.error(f"recv error: {e!r}")

    async def _send_batch(self, peer: str, payloads: List[bytes], attempts: int) -> bool:
        for _ in range(attempts):
            if self._is_server:
                ok = await self._conn.send(payloads, peer, timeout=self._send_timeout)
            else:
                ok = await self._conn.send(payloads, timeout=self._send_timeout)
            if ok:
                return True
        return False

    async def _send_group(self, peer: str, items: list) -> None:
        messages = [it for it in items if it[0] >= 0]
        attempts = self._send_retries if messages else 1  # heartbeats are tried once
        try:
            if await self._send_batch(peer, [it[2] for it in items], attempts):
                return
        except Exception as e:
            if self.logger is not None:
                self.logger.warning(f"send to {peer} failed: {e!r}")
        if not messages:
            return
        if peer in self._forgotten or self.is_lost(peer):
            if self.logger is not None:
                self.logger.warning(f"dropping {len(messages)} messages for lost peer {peer}")
            return
        if self.logger is not None:
            self.logger.warning(f"send to {peer} failed: requeuing {len(messages)}")
        await asyncio.sleep(_RESEND_DELAY)
        for it in messages:
            self._outbox.put_nowait(it)

    async def _send_loop(self) -> None:
        while True:
            items = [await self._outbox.get()]
            while True:
                try:
                    items.append(self._outbox.get_nowait())
                except asyncio.QueueEmpty:
                    break
            groups: Dict[str, list] = {}
            for it in items:
                groups.setdefault(it[1], []).append(it)
            try:
                if len(groups) == 1:
                    ((peer, group),) = groups.items()
                    await self._send_group(peer, group)
                else:  # side by side: a peer that does not ACK holds up no other
                    await asyncio.gather(*(self._send_group(p, g) for p, g in groups.items()))
            finally:
                for _ in items:
                    self._outbox.task_done()
