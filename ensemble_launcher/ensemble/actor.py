import asyncio
import collections
import inspect
import os
import secrets
import shutil
import time
import traceback
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import cloudpickle
from typing_extensions import Unpack

from ensemble_launcher.comm.pipe import (
    AsyncTransport,
    AsyncZMQDealerConnection,
    ClientConnection,
    ServerConnection,
    ServerConnectionState,
    decode_identity,
    transport_registry,
)
from ensemble_launcher.ensemble.ensemble import Task, TaskKwargs
from ensemble_launcher.logging import setup_logger

_READY_SENTINEL = b"__ACTOR_READY__"
# Pings (handle -> actor) and pongs (actor -> handle). Never deduplicated, never invoked.
_HEARTBEAT_SENTINEL = b"__ACTOR_HEARTBEAT__"
# Output-queue priority of heartbeats: below every call and reply (those use the send counter),
# so a backlog never delays them, and still unique (base + counter), so the queue never has
# to compare the rest of the tuple.
_HEARTBEAT_PRIORITY = -(2**62)
_MAX_TRACEBACK_CHARS = 8192
# After a failed batch send, wait this long before it is tried again (no hot loop on a
# peer that is gone).
_RESEND_DELAY = 0.05


def action(fn: Callable):
    fn.__action_name__ = fn.__name__
    return fn


class ActorCallError(Exception):
    """An action failed on the actor (or could not reach it). ``info`` is what the actor
    sent: ``type``, ``message``, ``traceback`` (its tail), ``lost``."""

    def __init__(self, action_name: str, actor_id: Optional[str], info: Dict[str, Any]):
        self.action_name = action_name
        self.actor_id = actor_id
        self.info = info
        text = f"{action_name} on {actor_id} failed: {info.get('type')}: {info.get('message')}"
        if info.get("traceback"):
            text += f"\n--- remote traceback ---\n{info['traceback']}"
        super().__init__(text)


class ActorLost(ActorCallError):
    """The actor stopped answering heartbeats (or its handle closed) before replying. The
    action may or may not have run."""


def _error_info(exc: BaseException, lost: bool = False) -> Dict[str, Any]:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    if len(tb) > _MAX_TRACEBACK_CHARS:
        tb = "..." + tb[-_MAX_TRACEBACK_CHARS:]
    return {"type": type(exc).__name__, "message": str(exc), "traceback": tb, "lost": lost}


def _lost_info(message: str) -> Dict[str, Any]:
    return {"type": "ActorLost", "message": message, "traceback": "", "lost": True}


def _error_from_info(action_name: str, actor_id: Optional[str], info: Any) -> ActorCallError:
    if not isinstance(info, dict):
        info = {"type": "Error", "message": str(info), "traceback": "", "lost": False}
    cls = ActorLost if info.get("lost") else ActorCallError
    return cls(action_name, actor_id, info)


def _make_payload(data: Any, req_id: Optional[str] = None) -> Tuple[str, bytes]:
    """``(req_id, wire bytes)``. The id doubles as the dedup id: a resend reuses the bytes."""
    req_id = req_id or uuid.uuid4().hex
    return req_id, cloudpickle.dumps((req_id, data))


def _is_sentinel(msg: Any, sentinel: bytes) -> bool:
    return isinstance(msg, bytes) and msg == sentinel


def _drain_and_group(queue, first_item, key_index, payload_index):
    groups = {}
    items = [first_item]
    while True:
        try:
            items.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    for item in items:
        target = item[key_index]
        groups.setdefault(target, []).append(item)
    return groups


# --------------------------------------------------------------------------- #
#  Handles                                                                      #
# --------------------------------------------------------------------------- #


class _HandleBase:
    """What both handles share: calls matched to replies by request id, the send and
    receive loops, and heartbeats (the handle pings every actor it watches each
    ``heartbeat_interval``; the actor answers; an actor not heard from for
    ``heartbeat_timeout`` is lost: its pending calls fail with `ActorLost`)."""

    def __init__(
        self,
        conn: Union[ClientConnection, ServerConnection],
        actions: Dict[str, inspect.Signature],
        default_target_id: Optional[str] = None,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
    ):
        self._conn = conn
        self._actions = actions
        self._default_target_id = default_target_id
        self._send_timeout = send_timeout
        self._send_retries = send_retries
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_timeout = heartbeat_timeout
        self._output_queue: Optional[asyncio.PriorityQueue] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._send_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._seen_messages: collections.OrderedDict = collections.OrderedDict()
        self._seen_messages_max: int = 10000
        self._send_counter: int = 0
        # req_id -> (future, target, action name)
        self._pending: Dict[str, Tuple[asyncio.Future, Optional[str], str]] = {}
        self._watched: Set[str] = set()
        self._last_seen: Dict[str, float] = {}
        self._lost_events: Dict[str, asyncio.Event] = {}
        self._lost_reasons: Dict[str, str] = {}
        self.logger = None

    # ------------------------------ lifecycle ------------------------------ #

    async def open(self):
        self.logger = setup_logger(name=self._conn.identity, subdir="handles")
        self._output_queue = asyncio.PriorityQueue()
        await self._conn.open()
        self._recv_task = asyncio.create_task(self._recv_loop())
        self._send_task = asyncio.create_task(self._send_loop())
        if self._heartbeat_interval:
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def close(self):
        for task in (self._heartbeat_task, self._recv_task, self._send_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        for req_id, (fut, tid, name) in list(self._pending.items()):
            if not fut.done():
                fut.set_exception(ActorLost(name, tid, _lost_info("handle closed")))
        self._pending.clear()
        await self._conn.close()

    # ------------------------------ calls ---------------------------------- #

    def _target(self, target_id: Optional[str]) -> Optional[str]:
        return target_id or self._default_target_id

    async def _before_send(self, target_id: Optional[str]) -> None:
        """Wait until ``target_id`` can take messages (a private actor: until it is ready)."""

    def _queue(self, payload: bytes, target_id: Optional[str], priority: Optional[int] = None):
        if priority is None:
            priority = self._send_counter
        self._output_queue.put_nowait((priority, payload, target_id))
        self._send_counter += 1

    async def call_action(
        self,
        action_name: str,
        args: tuple = (),
        kwargs: Optional[dict] = None,
        target_id: Optional[str] = None,
    ) -> Any:
        """Run one action on ``target_id`` (default: the default target) and return its
        result. Raises `ActorCallError` if the action raised, `ActorLost` if the actor was
        lost before it replied."""
        tid = self._target(target_id)
        if tid is not None and self.is_lost(tid):
            raise ActorLost(action_name, tid, _lost_info("actor is lost"))
        await self._before_send(tid)
        req_id, payload = _make_payload((action_name, tuple(args), kwargs))
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = (fut, tid, action_name)
        self._queue(payload, tid)
        try:
            return await fut
        finally:
            self._pending.pop(req_id, None)

    # ------------------------------ liveness ------------------------------- #

    def alive(self, actor_id: Optional[str] = None) -> bool:
        tid = self._target(actor_id)
        return tid in self._watched and not self.is_lost(tid)

    def is_lost(self, actor_id: Optional[str] = None) -> bool:
        ev = self._lost_events.get(self._target(actor_id))
        return ev is not None and ev.is_set()

    async def lost(self, actor_id: Optional[str] = None) -> str:
        """Return once the actor is lost (no heartbeat for ``heartbeat_timeout``, or
        `mark_lost`), with why."""
        tid = self._target(actor_id)
        await self._lost_events.setdefault(tid, asyncio.Event()).wait()
        return self._lost_reasons.get(tid, "lost")

    def forget(self, actor_id: str) -> None:
        """Stop tracking an actor for good (its owner is done with it): no more pings, and a
        late ready signal from it is ignored."""
        self._watched.discard(actor_id)
        self._last_seen.pop(actor_id, None)

    def _on_stopped(self, actor_id: str) -> None:
        """The actor confirmed `stop`: it is gone, so it is lost (reason ``"stopped"``,
        failing calls still waiting on it) and no longer pinged."""
        self.mark_lost(actor_id, "stopped")
        self._watched.discard(actor_id)

    def mark_lost(self, actor_id: str, reason: str = "actor is lost") -> None:
        """Declare an actor lost now: fail its pending calls with `ActorLost`."""
        ev = self._lost_events.setdefault(actor_id, asyncio.Event())
        if ev.is_set():
            return
        ev.set()
        self._lost_reasons[actor_id] = reason
        if self.logger is not None:
            self.logger.warning(f"actor {actor_id} lost: {reason}")
        for req_id, (fut, tid, name) in list(self._pending.items()):
            if tid == actor_id:
                del self._pending[req_id]
                if not fut.done():
                    fut.set_exception(ActorLost(name, tid, _lost_info(reason)))
        self._on_lost(actor_id)

    def _watch(self, actor_id: str) -> None:
        self._watched.add(actor_id)
        self._last_seen[actor_id] = asyncio.get_running_loop().time()
        self._lost_events.setdefault(actor_id, asyncio.Event()).clear()

    def _mark_seen(self, actor_id: Optional[str]) -> None:
        if actor_id not in self._watched:
            return
        self._last_seen[actor_id] = asyncio.get_running_loop().time()
        ev = self._lost_events.get(actor_id)
        if ev is not None and ev.is_set():
            ev.clear()
            if self.logger is not None:
                self.logger.info(f"actor {actor_id} answers again")
            self._on_recovered(actor_id)

    def _on_lost(self, actor_id: str) -> None:
        pass

    def _on_recovered(self, actor_id: str) -> None:
        pass

    async def _heartbeat_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            now = loop.time()
            for tid in list(self._watched):
                if now - self._last_seen.get(tid, now) > self._heartbeat_timeout:
                    self.mark_lost(tid, f"no heartbeat for {self._heartbeat_timeout}s")
                _, payload = _make_payload(_HEARTBEAT_SENTINEL)
                self._queue(payload, tid, priority=_HEARTBEAT_PRIORITY + self._send_counter)

    # ------------------------------ loops ---------------------------------- #

    def _sender_key(self, frames) -> Optional[str]:
        """Which actor sent ``frames``."""
        return decode_identity(frames[0])[0]

    def _on_ready(self, actor_id: str) -> None:
        pass

    def _on_reply(self, sender: Optional[str], msg: Any) -> None:
        action_name, result, req_id, ok = msg
        entry = self._pending.pop(req_id, None)
        if entry is None:  # its caller gave up (cancelled, or the actor was declared lost)
            self.logger.info(f"dropping a reply to {action_name} from {sender}: no caller")
            return
        fut, tid, _ = entry
        if not fut.done():
            if ok:
                fut.set_result(result)
            else:
                fut.set_exception(_error_from_info(action_name, tid, result))
        if action_name == "stop" and ok and tid is not None:
            self._on_stopped(tid)

    async def _recv_loop(self):
        try:
            while True:
                try:
                    frames = await self._conn.recv()
                    sender = self._sender_key(frames)
                    self._mark_seen(sender)
                    for frame in frames[1:]:
                        msg_id, msg = cloudpickle.loads(frame)
                        if _is_sentinel(msg, _HEARTBEAT_SENTINEL):
                            continue
                        if msg_id in self._seen_messages:
                            continue
                        self._seen_messages[msg_id] = 1
                        if len(self._seen_messages) > self._seen_messages_max:
                            self._seen_messages.popitem(last=False)
                        if _is_sentinel(msg, _READY_SENTINEL):
                            self._on_ready(sender)
                        else:
                            self._on_reply(sender, msg)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self.logger.error(f"handle recv error: {e!r}")
        except asyncio.CancelledError:
            pass

    async def _send_batch(self, payloads: List[bytes], target_id: Optional[str]) -> bool:
        for _ in range(self._send_retries):
            if isinstance(self._conn, ServerConnection):
                ok = await self._conn.send(payloads, target_id, timeout=self._send_timeout)
            else:
                ok = await self._conn.send(payloads, timeout=self._send_timeout)
            if ok:
                return True
        return False

    async def _send_loop(self):
        try:
            while True:
                first = await self._output_queue.get()
                # key_index=2 is target_id in (priority, payload, target_id)
                groups = _drain_and_group(self._output_queue, first, key_index=2, payload_index=1)
                for target_id, items in groups.items():
                    tid = target_id or self._default_target_id
                    try:
                        if await self._send_batch([it[1] for it in items], tid):
                            continue
                    except Exception as e:
                        self.logger.warning(f"send to {tid} failed: {e!r}")
                    # Heartbeats are not resent, nor anything for a lost actor.
                    keep = [it for it in items if it[0] >= 0 and not self.is_lost(tid)]
                    if keep:
                        self.logger.warning(f"Batch send to {tid} failed. Requeuing")
                        await asyncio.sleep(_RESEND_DELAY)
                        for it in keep:
                            self._output_queue.put_nowait(it)
        except asyncio.CancelledError:
            pass


class ActorHandle(_HandleBase):
    """A handle on a `PublicActor` (a DEALER on its ROUTER)."""

    def __getattr__(self, name):
        _actions = self.__dict__.get("_actions")
        if _actions is not None and name in _actions:
            sig = _actions[name]

            async def proxy(*args, target_id: Optional[str] = None, **kwargs):
                return await self.call_action(name, args, kwargs, target_id=target_id)

            proxy.__name__ = name
            proxy.__qualname__ = name
            proxy.__signature__ = sig
            proxy.__annotations__ = {
                k: v.annotation
                for k, v in sig.parameters.items()
                if v.annotation is not inspect.Parameter.empty
            }
            return proxy
        _conn = self.__dict__.get("_conn")
        if _conn is not None and hasattr(_conn, name):
            return getattr(_conn, name)
        raise AttributeError(f"No attribute named {name}")

    async def open(self):
        await super().open()
        if self._heartbeat_interval and self._default_target_id is not None:
            self._watch(self._default_target_id)

    async def close(self):
        await asyncio.sleep(0.1)  # let replies already on the way land
        await super().close()

    def _sender_key(self, frames) -> Optional[str]:
        # One peer: the actor. Its ROUTER identity is not the id calls are addressed to.
        return self._default_target_id


class PrivateActorHandle(_HandleBase):
    """A handle on `PrivateActor`s (a ROUTER they dial). Tracks which actors are ready."""

    def __init__(
        self,
        conn: ServerConnection,
        actions: Dict[str, inspect.Signature],
        flush_interval: float = 0.01,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        default_target_id: Optional[str] = None,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
        ready_timeout: Optional[float] = 600.0,
    ):
        """``ready_timeout``: an actor waited for (`wait_actor_ready`, or a call to it) that
        has not signalled ready that long after the first wait is lost, like one that stops
        answering heartbeats. ``None``: wait for ever."""
        super().__init__(
            conn,
            actions,
            default_target_id=default_target_id,
            send_timeout=send_timeout,
            send_retries=send_retries,
            heartbeat_interval=heartbeat_interval,
            heartbeat_timeout=heartbeat_timeout,
        )
        self._ready_timeout = ready_timeout
        self._flush_interval = flush_interval
        self._ready_actors: set = set()
        self._ready_events: Dict[str, asyncio.Event] = {}
        self._ready_condition: asyncio.Condition = asyncio.Condition()
        self._ready_deadlines: Dict[str, asyncio.TimerHandle] = {}  # see `_start_ready_deadline`
        self._forgotten: Set[str] = set()  # a late ready signal from these is ignored

    def __getattr__(self, name):
        _actions = self.__dict__.get("_actions")
        if _actions is not None and name in _actions:
            sig = _actions[name]

            async def proxy(*args, actor_id: Optional[str] = None, **kwargs):
                tid = actor_id or self._default_target_id
                if tid is None:
                    raise ValueError(f"actor_id required for {name}() (no default_target_id set)")
                return await self.call_action(name, args, kwargs, target_id=tid)

            params = list(sig.parameters.values())
            actor_id_param = inspect.Parameter(
                "actor_id",
                inspect.Parameter.KEYWORD_ONLY,
                default=None,
                annotation=Optional[str],
            )
            if len(params) > 0 and params[-1].kind == inspect.Parameter.VAR_KEYWORD:
                params.insert(-1, actor_id_param)
            else:
                params.append(actor_id_param)
            proxy.__name__ = name
            proxy.__qualname__ = name
            proxy.__signature__ = sig.replace(parameters=params)
            proxy.__annotations__ = {
                k: v.annotation
                for k, v in sig.parameters.items()
                if v.annotation is not inspect.Parameter.empty
            }
            return proxy

        raise AttributeError(f"No attribute named {name}")

    @property
    def ready_actors(self) -> Set:
        return self._ready_actors

    async def _before_send(self, target_id: Optional[str]) -> None:
        if target_id is None:
            raise ValueError("a private actor handle needs a target id")
        await self.wait_actor_ready(target_id)

    def _start_ready_deadline(self, actor_id: str) -> None:
        """First wait for an actor not ready yet: with ``ready_timeout`` set, it is lost if
        it has not signalled ready by then, so one that fails to start is reported like one
        that dies later."""
        if self._ready_timeout is None or actor_id in self._ready_deadlines:
            return
        self._ready_deadlines[actor_id] = asyncio.get_running_loop().call_later(
            self._ready_timeout, self._ready_deadline_passed, actor_id
        )

    def _ready_deadline_passed(self, actor_id: str) -> None:
        if actor_id not in self._ready_actors:
            self.mark_lost(actor_id, f"not ready after {self._ready_timeout}s")

    async def wait_actor_ready(self, actor_id: str) -> None:
        """Return once ``actor_id`` has signalled ready; raise `ActorLost` if it is lost
        first."""
        if actor_id in self._ready_actors:
            return
        ready = self._ready_events.setdefault(actor_id, asyncio.Event())
        lost = self._lost_events.setdefault(actor_id, asyncio.Event())
        self._start_ready_deadline(actor_id)
        if not lost.is_set():
            waiters = [asyncio.ensure_future(ready.wait()), asyncio.ensure_future(lost.wait())]
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waiters:
                    w.cancel()
        if not ready.is_set():
            reason = self._lost_reasons.get(actor_id, "lost")
            raise ActorLost("wait_actor_ready", actor_id, _lost_info(reason))

    def _on_ready(self, actor_id: str) -> None:
        if actor_id in self._forgotten:
            return
        deadline = self._ready_deadlines.get(actor_id)
        if deadline is not None:
            deadline.cancel()  # (kept: one deadline per actor, never restarted)
        self._ready_actors.add(actor_id)
        self._ready_events.setdefault(actor_id, asyncio.Event()).set()
        if self._heartbeat_interval:
            self._watch(actor_id)
        asyncio.get_running_loop().create_task(self._notify_ready())

    async def _notify_ready(self):
        async with self._ready_condition:
            self._ready_condition.notify_all()

    def _on_lost(self, actor_id: str) -> None:
        self._ready_actors.discard(actor_id)
        ev = self._ready_events.get(actor_id)
        if ev is not None:
            ev.clear()

    def _on_recovered(self, actor_id: str) -> None:
        self._on_ready(actor_id)

    def forget(self, actor_id: str) -> None:
        super().forget(actor_id)
        self._forgotten.add(actor_id)
        deadline = self._ready_deadlines.pop(actor_id, None)
        if deadline is not None:
            deadline.cancel()
        self._ready_actors.discard(actor_id)
        self._ready_events.pop(actor_id, None)

    async def wait_for_ready(self, expected: int, timeout: Optional[float] = None):
        async def _wait_for_condition():
            async with self._ready_condition:
                await self._ready_condition.wait_for(lambda: len(self._ready_actors) >= expected)

        if timeout is not None:
            try:
                await asyncio.wait_for(_wait_for_condition(), timeout=timeout)
            except asyncio.TimeoutError:
                self.logger.error(
                    f"Only {len(self._ready_actors)}/{expected} ready after {timeout}s"
                )
                raise
        else:
            await _wait_for_condition()


# --------------------------------------------------------------------------- #
#  Actors                                                                       #
# --------------------------------------------------------------------------- #


class _ActorBase(ABC):
    # Whether the actor stops itself when no handle has been heard from for
    # ``orphan_timeout`` (private actors: their one handle is gone).
    _stops_when_orphaned = False

    def __init__(
        self,
        name: str,
        max_workers: int = 1,
        run_in_executor: bool = True,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        orphan_timeout: Optional[float] = None,
    ):
        self._name = name
        self._secret = secrets.token_hex(16)
        self._conn: Union[ServerConnection, ClientConnection] = None
        self._stop: asyncio.Event = None
        self._input_queue: asyncio.Queue = None
        self._output_queue: asyncio.Queue = None
        self.logger = None
        self._sync_executor = None
        self._loop = None
        self._max_workers = max_workers
        self._send_timeout = send_timeout
        self._send_retries = send_retries
        self._free_slots = None
        self._running_tasks = None
        self._run_in_executor = run_in_executor
        self._orphan_timeout = orphan_timeout
        self._seen_messages: collections.OrderedDict = collections.OrderedDict()
        self._seen_messages_max: int = 10000
        self._send_counter = 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.__actions__ = {}
        for base in cls.__mro__:
            for attr in base.__dict__.values():
                if callable(attr) and hasattr(attr, "__action_name__"):
                    cls.__actions__.setdefault(attr.__action_name__, attr)

    def _init_runtime(self):
        self.logger = setup_logger(name=self._name, subdir="actors")
        self._stop = asyncio.Event()
        self._input_queue = asyncio.Queue()
        self._output_queue = asyncio.PriorityQueue()
        self._sync_executor = ThreadPoolExecutor(max_workers=self._max_workers)
        self._loop = asyncio.get_running_loop()
        self._free_slots = asyncio.Semaphore(self._max_workers)
        self._running_tasks = set()
        self._recv_task = None
        self._send_task = None
        self._main_loop_task = None
        self._watch_task = None
        self._last_heard: Dict[str, float] = {}
        self._watch_started = self._loop.time()

    @property
    def secret(self) -> str:
        return self._secret

    @property
    def name(self) -> str:
        return self._name

    @property
    def orphan_timeout(self) -> Optional[float]:
        return self._orphan_timeout

    @orphan_timeout.setter
    def orphan_timeout(self, value: Optional[float]) -> None:
        self._orphan_timeout = value

    def _extract_sender(self, frames) -> str:
        _, id, secret = decode_identity(frames[0])
        return f"{id}:{secret}"

    @abstractmethod
    def create_handle(self, *args, **kwargs): ...

    @classmethod
    def _build_action_signatures(cls) -> Dict[str, inspect.Signature]:
        sigs = {}
        for name, fn in cls.__actions__.items():
            sig = inspect.signature(fn)
            params = [p for p in sig.parameters.values() if p.name != "self"]
            sigs[name] = sig.replace(parameters=params)
        return sigs

    @abstractmethod
    async def _run(self): ...

    # ------------------------------ outgoing ------------------------------- #

    def _queue_reply(self, target_id: Optional[str], action_name: str, result, req_id, ok: bool):
        _, payload = _make_payload((action_name, result, req_id, ok))
        self._output_queue.put_nowait((self._send_counter, target_id, payload))
        self._send_counter += 1

    def _queue_heartbeat(self, target_id: str):
        _, payload = _make_payload(_HEARTBEAT_SENTINEL)
        self._output_queue.put_nowait(
            (_HEARTBEAT_PRIORITY + self._send_counter, target_id, payload)
        )
        self._send_counter += 1

    # ------------------------------ loops ---------------------------------- #

    async def _recv(self):
        self.logger.info("Receive loop started.")
        while not self._stop.is_set():
            try:
                frames = await self._conn.recv(timeout=5.0)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self.logger.warning(f"Recv failed: {e!r}")
                continue
            try:
                sender_id = self._extract_sender(frames)
                self._last_heard[sender_id] = self._loop.time()
                for frame in frames[1:]:
                    msg_id, args = cloudpickle.loads(frame)
                    if _is_sentinel(args, _HEARTBEAT_SENTINEL):
                        self._queue_heartbeat(sender_id)  # the pong
                        continue
                    if msg_id in self._seen_messages:
                        continue
                    self._seen_messages[msg_id] = 1
                    if len(self._seen_messages) > self._seen_messages_max:
                        self._seen_messages.popitem(last=False)
                    self.logger.info(f"Received {msg_id} from {sender_id}")
                    await self._input_queue.put((sender_id, msg_id, args))
            except Exception as e:
                self.logger.warning(f"Bad message: {e!r}")

    async def _send(self):
        self.logger.info("Send loop started.")
        while not self._stop.is_set():
            try:
                first = await asyncio.wait_for(self._output_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            # key_index=1 is target_id in (priority, target_id, payload)
            groups = _drain_and_group(self._output_queue, first, key_index=1, payload_index=2)
            for target_id, items in groups.items():
                payloads = [it[2] for it in items]
                try:
                    success = False
                    for _ in range(self._send_retries):
                        if isinstance(self._conn, ServerConnection):
                            success = await self._conn.send(
                                payloads, target_id, timeout=self._send_timeout
                            )
                        else:
                            success = await self._conn.send(payloads, timeout=self._send_timeout)
                        if success:
                            break
                    if not success:
                        keep = [it for it in items if it[0] >= 0]  # pongs are not resent
                        if keep:
                            self.logger.warning(f"Batch send to {target_id} failed. Requeuing")
                            await asyncio.sleep(_RESEND_DELAY)
                            for it in keep:
                                self._output_queue.put_nowait(it)
                except Exception as e:
                    self.logger.warning(f"Send failed with error: {str(e)}")

    async def _watch_handles(self):
        """Orphan detection: with ``orphan_timeout`` set, a private actor stops itself when
        nothing came from its handle for that long; a public one only forgets handles."""
        timeout = self._orphan_timeout
        if not timeout:
            return
        period = min(1.0, timeout / 4)
        self._watch_started = self._loop.time()
        while not self._stop.is_set():
            await asyncio.sleep(period)
            now = self._loop.time()
            if self._stops_when_orphaned:
                last = max(self._last_heard.values(), default=self._watch_started)
                if now - max(last, self._watch_started) > timeout:
                    self.logger.warning(f"No message from the handle for {timeout}s: stopping")
                    await self._finalize_stop(None, reply=False)
                    return
            else:
                for sender, t in list(self._last_heard.items()):
                    if now - t > timeout:
                        del self._last_heard[sender]

    async def _finalize_stop(
        self, sender_id: Optional[str], req_id: Optional[str] = None, reply: bool = True
    ):
        self.logger.info("Finalize stop started")
        current = asyncio.current_task()
        other_tasks = {t for t in self._running_tasks if t is not current}
        for t in other_tasks:
            t.cancel()
        await asyncio.gather(*other_tasks, return_exceptions=True)
        for t in (self._recv_task, self._send_task, self._watch_task):
            if t is not None and t is not current:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self.logger.info("All loops cancelled")
        await self.on_stop()
        if reply:
            _, payload = _make_payload(("stop", None, req_id, True))
            if isinstance(self._conn, ServerConnection):
                await self._conn.send(payload, sender_id)
            else:
                await self._conn.send(payload)
        await self._conn.close()
        self.logger.info("Connection closed")
        self._stop.set()

    @action
    async def stop(self, _sender_id: str = None, _req_id: str = None):
        await self._finalize_stop(_sender_id, _req_id)

    async def _execute(self, target_id: str, req_id: str, action_name: str, args, kwargs):
        act = self.__actions__.get(action_name)
        if act is None:
            raise AttributeError(f"{type(self).__name__} has no action {action_name!r}")
        self.logger.info(f"Invoking {action_name}")
        kwargs = dict(kwargs or {})
        if action_name == "stop":
            kwargs["_sender_id"] = target_id
            kwargs["_req_id"] = req_id
        if inspect.iscoroutinefunction(act):
            return await act(self, *args, **kwargs)
        if inspect.isasyncgenfunction(act):
            raise TypeError("Actors don't support async generators yet.")
        if self._run_in_executor:
            return await self._loop.run_in_executor(
                self._sync_executor, partial(act, self, *args, **kwargs)
            )
        return act(self, *args, **kwargs)

    async def _invoke(self, target_id: str, req_id: str, msg: Tuple):
        """Run one call ``(action_name, args, kwargs)`` and reply, with ``ok=False`` and the
        error if it raised."""
        action_name, args, kwargs = msg
        async with self._free_slots:
            try:
                result = await self._execute(target_id, req_id, action_name, args, kwargs)
            except Exception as e:
                self.logger.error(f"{action_name} failed: {e!r}")
                self._queue_reply(target_id, action_name, _error_info(e), req_id, False)
                return
            if action_name != "stop":  # `_finalize_stop` sends the stop reply
                self._queue_reply(target_id, action_name, result, req_id, True)

    def _task_done_callback(self, task: asyncio.Task):
        self._running_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self.logger.error(f"Invoke task failed with error: {exc}")

    async def _main_loop(self):
        self.logger.info("Main loop started.")
        while True:
            try:
                target_id, req_id, msg = await asyncio.wait_for(
                    self._input_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue
            task = asyncio.create_task(self._invoke(target_id, req_id, msg))
            self._running_tasks.add(task)
            task.add_done_callback(self._task_done_callback)

    async def _wait_stopped(self):
        await self._stop.wait()
        for t in (self._main_loop_task, self._watch_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass

    async def on_start(self):
        pass

    async def on_stop(self):
        pass

    def __call__(self):
        from ensemble_launcher.loop import run

        run(self._run())

    def create_task(
        self,
        task_id: str,
        nnodes: int,
        ppn: int,
        **kwargs: Unpack[TaskKwargs],
    ) -> Task:
        return Task(
            task_id=task_id,
            nnodes=nnodes,
            ppn=ppn,
            executable=self,
            **kwargs,
        )


class PublicActor(_ActorBase):
    def __init__(
        self,
        name: str,
        transport: str = "zmq",
        ckpt_dir: Optional[str] = None,
        max_workers: int = 2,
        run_in_executor: bool = True,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        orphan_timeout: Optional[float] = None,
    ):
        super().__init__(
            name,
            max_workers=max_workers,
            send_timeout=send_timeout,
            send_retries=send_retries,
            run_in_executor=run_in_executor,
            orphan_timeout=orphan_timeout,
        )
        # A ckpt_dir this actor made is removed when it stops; one passed in is kept.
        # It is created in _run, in the actor's own process, so an actor that is built
        # but never run leaves nothing behind.
        self._owns_ckpt_dir = ckpt_dir is None
        if ckpt_dir is None:
            ckpt_dir = f"{os.getcwd()}/.actor_ckpt_{uuid.uuid4().hex[:6]}"
        self._ckpt_dir = ckpt_dir
        self._transport_classes = transport_registry.get(transport)
        self._transport: AsyncTransport = None
        self._transport_started = False
        self._handle_counter = 0

    def _make_validator(self) -> Callable:
        def validator(sender_id: str, sender_secret: str):
            if sender_secret == self.secret:
                return True
            return False

        return validator

    @property
    def ckpt_dir(self) -> str:
        return self._ckpt_dir

    def create_handle(
        self,
        timeout=300,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
    ) -> Optional[ActorHandle]:
        fname = f"{self.ckpt_dir}/{self.name}.ckpt"
        start = time.time()
        while time.time() - start < timeout:
            if os.path.exists(fname):
                break
            time.sleep(1.0)

        if time.time() - start > timeout:
            return

        state_cls: ServerConnectionState = self._transport_classes["server_connection_state"]
        with open(fname, "r") as f:
            json_str = f.read()
        server_state = state_cls.deserialize(json_str)
        if server_state.transport_type == "zmq":
            handle_id = self._handle_counter
            self._handle_counter += 1
            clientconn = AsyncZMQDealerConnection(
                f"{self.name}-handle-{handle_id}",
                self.secret,
                remote_address=server_state.address,
            )
        else:
            raise NotImplementedError("Only zmq is implemented")

        return ActorHandle(
            clientconn,
            self._build_action_signatures(),
            default_target_id=f"{self.name}:{self.secret}",
            heartbeat_interval=heartbeat_interval,
            heartbeat_timeout=heartbeat_timeout,
        )

    def _start_transport(self):
        if self._transport_started:
            return
        self._transport = self._transport_classes["transport"]()
        self._server_id = self._name
        self._server_secret = secrets.token_hex(16)
        self._conn = self._transport.get_server_connection(
            self._server_id, self._server_secret, address=None
        )

        self._conn.set_unknown_sender_validator(self._make_validator())

        self._transport_started = True

    async def _run(self):
        self._init_runtime()

        await self.on_start()

        self._start_transport()
        await self._conn.open()

        os.makedirs(self.ckpt_dir, exist_ok=True)
        try:
            fname = f"{self.ckpt_dir}/{self.name}.ckpt"
            with open(fname, "w") as f:
                f.write(self._conn.get_state().serialize())

            self.logger.info("Done opening the server!")

            self._recv_task = asyncio.create_task(self._recv())
            self._send_task = asyncio.create_task(self._send())
            self._main_loop_task = asyncio.create_task(self._main_loop())
            self._watch_task = asyncio.create_task(self._watch_handles())

            await self._wait_stopped()
        finally:
            if self._owns_ckpt_dir:
                shutil.rmtree(self.ckpt_dir, ignore_errors=True)


class PrivateActor(_ActorBase):
    _stops_when_orphaned = True

    def __init__(
        self,
        name: str,
        client_conn: ClientConnection,
        max_workers: int = 2,
        run_in_executor: bool = True,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        orphan_timeout: Optional[float] = 30.0,
    ):
        super().__init__(
            name,
            max_workers=max_workers,
            send_timeout=send_timeout,
            send_retries=send_retries,
            run_in_executor=run_in_executor,
            orphan_timeout=orphan_timeout,
        )
        self._conn = client_conn

    @classmethod
    def create_handle(
        cls,
        server_conn: ServerConnection,
        default_target_id: Optional[str] = None,
        **kwargs,
    ) -> PrivateActorHandle:
        return PrivateActorHandle(
            server_conn,
            cls._build_action_signatures(),
            default_target_id=default_target_id,
            **kwargs,
        )

    async def _signal_ready(self):
        _, payload = _make_payload(_READY_SENTINEL)
        await self._output_queue.put((self._send_counter, None, payload))
        self._send_counter += 1
        self.logger.info("Pushed ready signal to the output queue.")

    async def _run(self):
        self._init_runtime()

        await self.on_start()

        await self._conn.open()

        self.logger.info("Connected to server, ready!")

        self._recv_task = asyncio.create_task(self._recv())
        self._send_task = asyncio.create_task(self._send())
        self._main_loop_task = asyncio.create_task(self._main_loop())
        self._ready_task = asyncio.create_task(self._signal_ready())  # keep a reference
        self._watch_task = asyncio.create_task(self._watch_handles())

        await self._wait_stopped()


Actor = PublicActor


def actor(fn: Callable) -> PublicActor:
    class _FnActor(PublicActor):
        @action
        def call(self, *args: Any) -> Any:
            return fn(*args)

    _FnActor.__name__ = fn.__name__
    _FnActor.__qualname__ = fn.__qualname__
    return _FnActor(name=fn.__name__)
