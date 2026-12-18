"""Actors: long-lived stateful objects whose `action`s are called from outside.

Two roles, one connection layer under both:

- `Actor` (the callee) takes a connection, server or client, runs its actions and replies
  to the peer each request came from.
- `ActorHandle` (the caller) takes the other end and calls actions; replies are matched to
  calls by request id.

Both talk through a `_PeerEndpoint`, which is all that knows whether its connection binds
or dials (fan-in: many handles dial one actor; fan-out: many actors dial one handle), and
which does readiness, heartbeats, retries and dedup for both sides alike.
"""

import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable, Dict, Optional, Set, Tuple, Type, Union

from typing_extensions import Unpack

from ensemble_launcher.comm.pipe import ClientConnection, ServerConnection
from ensemble_launcher.ensemble.actor_errors import (
    ActorCallError,
    ActorLost,
    error_from_info,
    error_info,
    lost_info,
)
from ensemble_launcher.ensemble.ensemble import Task, TaskKwargs
from ensemble_launcher.ensemble.peer_endpoint import _PeerEndpoint
from ensemble_launcher.logging import setup_logger

__all__ = ["Actor", "ActorCallError", "ActorHandle", "ActorLost", "action", "actor"]


def action(fn: Callable):
    fn.__action_name__ = fn.__name__
    return fn


# --------------------------------------------------------------------------- #
#  Handle (the caller)                                                          #
# --------------------------------------------------------------------------- #


class ActorHandle:
    """Calls actions on actors over ``conn``. A client connection reaches one actor (the
    default); a server connection reaches every actor that dials in, named by ``actor_id``
    (or ``default_actor_id``). Each action is a method: ``await handle.add(1, 2,
    actor_id=...)``.

    An actor not heard from for ``heartbeat_timeout`` is lost: its pending calls fail with
    `ActorLost`, `lost(id)` returns, `alive(id)` is False (anything heard from it later
    clears that). ``ready_timeout``: an actor waited for that has not been heard from that
    long after the first wait is lost too (a failed start)."""

    def __init__(
        self,
        conn: Union[ServerConnection, ClientConnection],
        actions: Dict[str, inspect.Signature],
        default_actor_id: Optional[str] = None,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
        ready_timeout: Optional[float] = 600.0,
    ):
        self._actions = actions
        self._endpoint = _PeerEndpoint(
            conn,
            send_timeout=send_timeout,
            send_retries=send_retries,
            heartbeat_interval=heartbeat_interval,
            heartbeat_timeout=heartbeat_timeout,
            ready_timeout=ready_timeout,
            default_peer=default_actor_id,
        )
        self._endpoint.on_peer_lost = self._fail_pending
        # req_id -> (future, actor id, action name)
        self._pending: Dict[str, Tuple[asyncio.Future, str, str]] = {}
        self._recv_task: Optional[asyncio.Task] = None
        self.logger = None

    def __getattr__(self, name):
        actions = self.__dict__.get("_actions")
        if actions is None or name not in actions:
            raise AttributeError(f"No attribute named {name}")
        sig = actions[name]

        async def proxy(*args, actor_id: Optional[str] = None, **kwargs):
            return await self.call_action(name, args, kwargs, actor_id=actor_id)

        params = list(sig.parameters.values())
        actor_id_param = inspect.Parameter(
            "actor_id", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Optional[str]
        )
        if params and params[-1].kind == inspect.Parameter.VAR_KEYWORD:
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

    # ------------------------------ lifecycle ------------------------------ #

    async def open(self):
        self.logger = setup_logger(name=self._endpoint.identity, subdir="handles")
        self._endpoint.logger = self.logger
        await self._endpoint.open()
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def close(self):
        if self._recv_task is not None:
            self._recv_task.cancel()
            await asyncio.gather(self._recv_task, return_exceptions=True)
        for fut, actor_id, name in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(ActorLost(name, actor_id, lost_info("handle closed")))
        self._pending.clear()
        await self._endpoint.close()

    # ------------------------------ calls ---------------------------------- #

    async def call_action(
        self,
        action_name: str,
        args: tuple = (),
        kwargs: Optional[dict] = None,
        actor_id: Optional[str] = None,
    ) -> Any:
        """Run one action on ``actor_id`` (default: the default actor) and return its
        result. Raises ValueError with no actor to send to, `ActorCallError` if the action
        raised, `ActorLost` if the actor was lost before it replied."""
        actor_id = self._endpoint.resolve_peer(actor_id)
        if self._endpoint.is_lost(actor_id):
            reason = self._endpoint.lost_reason(actor_id) or "actor is lost"
            raise ActorLost(action_name, actor_id, lost_info(reason))
        await self._endpoint.wait_ready(actor_id)
        fut = asyncio.get_running_loop().create_future()
        req_id = self._endpoint.send(actor_id, (action_name, tuple(args), kwargs))
        self._pending[req_id] = (fut, actor_id, action_name)
        try:
            return await fut
        finally:
            self._pending.pop(req_id, None)

    def _fail_pending(self, actor_id: str, reason: str) -> None:
        for req_id, (fut, aid, name) in list(self._pending.items()):
            if aid == actor_id:
                del self._pending[req_id]
                if not fut.done():
                    fut.set_exception(ActorLost(name, aid, lost_info(reason)))

    async def _recv_loop(self):
        while True:
            peer, _, msg = await self._endpoint.recv()
            try:
                action_name, result, req_id, ok = msg
            except (TypeError, ValueError):
                self.logger.warning(f"dropping a malformed reply from {peer}")
                continue
            entry = self._pending.pop(req_id, None)
            if entry is None:  # its caller gave up (cancelled, or the actor was lost)
                self.logger.info(f"dropping a reply to {action_name} from {peer}: no caller")
            else:
                fut, actor_id, _ = entry
                if not fut.done():
                    if ok:
                        fut.set_result(result)
                    else:
                        fut.set_exception(error_from_info(action_name, actor_id, result))
            if action_name == "stop" and ok:
                # It is gone: lost (failing calls still waiting on it), and no more pings.
                self._endpoint.mark_lost(peer, "stopped")
                self._endpoint.forget(peer)

    # ------------------------------ liveness ------------------------------- #

    @property
    def ready_actors(self) -> Set[str]:
        return self._endpoint.ready_peers

    def alive(self, actor_id: Optional[str] = None) -> bool:
        return self._endpoint.alive(actor_id)

    def is_lost(self, actor_id: Optional[str] = None) -> bool:
        return self._endpoint.is_lost(actor_id)

    async def lost(self, actor_id: Optional[str] = None) -> str:
        """Return once the actor is lost, with why."""
        return await self._endpoint.lost(actor_id)

    def forget(self, actor_id: str) -> None:
        """Stop tracking an actor for good (its owner is done with it)."""
        self._endpoint.forget(actor_id)

    async def wait_actor_ready(self, actor_id: Optional[str] = None) -> None:
        """Return once the actor has been heard from; raise `ActorLost` if it is lost first."""
        await self._endpoint.wait_ready(actor_id)

    async def wait_for_ready(self, expected: int, timeout: Optional[float] = None) -> None:
        await self._endpoint.wait_for_ready(expected, timeout)


# --------------------------------------------------------------------------- #
#  Actor (the callee)                                                           #
# --------------------------------------------------------------------------- #


class Actor:
    """Runs its `action`s for whoever is on the other end of ``conn``, and replies to the
    peer each request came from. ``conn`` may be a server connection (handles dial in:
    fan-in) or a client connection (it dials a handle's server: fan-out); the actor does not
    care which. Build it, then run it in a process of its own (``actor()``, or as a task:
    `create_task`).

    ``orphan_timeout``: stop when no peer has been heard from for that long (heartbeats
    count, so this means no live peer). ``None``: never."""

    def __init__(
        self,
        name: str,
        conn: Union[ServerConnection, ClientConnection],
        max_workers: int = 2,
        run_in_executor: bool = True,
        send_timeout: float = 5.0,
        send_retries: int = 3,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
        orphan_timeout: Optional[float] = None,
    ):
        self._name = name
        self._conn = conn
        self._max_workers = max_workers
        self._run_in_executor = run_in_executor
        self._send_timeout = send_timeout
        self._send_retries = send_retries
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_timeout = heartbeat_timeout
        self._orphan_timeout = orphan_timeout
        self._endpoint: Optional[_PeerEndpoint] = None
        self.logger = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.__actions__ = {}
        for base in cls.__mro__:
            for attr in base.__dict__.values():
                if callable(attr) and hasattr(attr, "__action_name__"):
                    cls.__actions__.setdefault(attr.__action_name__, attr)

    @property
    def name(self) -> str:
        return self._name

    @property
    def orphan_timeout(self) -> Optional[float]:
        return self._orphan_timeout

    @orphan_timeout.setter
    def orphan_timeout(self, value: Optional[float]) -> None:
        self._orphan_timeout = value

    @classmethod
    def _build_action_signatures(cls) -> Dict[str, inspect.Signature]:
        sigs = {}
        for name, fn in cls.__actions__.items():
            sig = inspect.signature(fn)
            params = [p for p in sig.parameters.values() if p.name != "self"]
            sigs[name] = sig.replace(parameters=params)
        return sigs

    @classmethod
    def create_handle(
        cls, conn: Union[ServerConnection, ClientConnection], **kwargs
    ) -> ActorHandle:
        """A handle with this class's actions, on the other end of the actor's connection."""
        return ActorHandle(conn, cls._build_action_signatures(), **kwargs)

    # ------------------------------ runtime -------------------------------- #

    def _init_runtime(self):
        """Everything bound to the running loop; runs in the actor's own process."""
        self.logger = setup_logger(name=self._name, subdir="actors")
        self._endpoint = _PeerEndpoint(
            self._conn,
            send_timeout=self._send_timeout,
            send_retries=self._send_retries,
            heartbeat_interval=self._heartbeat_interval,
            heartbeat_timeout=self._heartbeat_timeout,
            logger=self.logger,
        )
        self._stop = asyncio.Event()
        self._sync_executor = ThreadPoolExecutor(max_workers=self._max_workers)
        self._loop = asyncio.get_running_loop()
        self._free_slots = asyncio.Semaphore(self._max_workers)
        self._running_tasks: Set[asyncio.Task] = set()
        self._main_loop_task: Optional[asyncio.Task] = None
        self._orphan_task: Optional[asyncio.Task] = None

    async def _start_loops(self):
        """Open the endpoint and start serving."""
        await self._endpoint.open()
        self._main_loop_task = asyncio.create_task(self._main_loop())
        self._orphan_task = asyncio.create_task(self._watch_orphan())

    async def _run(self):
        self._init_runtime()
        await self.on_start()
        await self._start_loops()
        self.logger.info("serving")
        await self._wait_stopped()

    def __call__(self):
        from ensemble_launcher.loop import run

        run(self._run())

    async def _next_request(self) -> Tuple[str, str, Any]:
        """The next request: ``(peer, req_id, (action_name, args, kwargs))``."""
        return await self._endpoint.recv()

    def _reply(self, peer: Optional[str], action_name: str, result, req_id, ok: bool) -> None:
        self._endpoint.send(peer, (action_name, result, req_id, ok))

    async def _main_loop(self):
        while True:
            peer, req_id, msg = await self._next_request()
            task = asyncio.create_task(self._invoke(peer, req_id, msg))
            self._running_tasks.add(task)
            task.add_done_callback(self._task_done_callback)

    def _task_done_callback(self, task: asyncio.Task):
        self._running_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self.logger.error(f"Invoke task failed with error: {exc!r}")

    async def _watch_orphan(self):
        timeout = self._orphan_timeout
        if not timeout:
            return
        period = min(1.0, timeout / 4)
        while not self._stop.is_set():
            await asyncio.sleep(period)
            if self._loop.time() - self._endpoint.last_heard() > timeout:
                self.logger.warning(f"No peer heard from for {timeout}s: stopping")
                await self._finalize_stop(None, reply=False)
                return

    async def _execute(self, peer: str, req_id: str, action_name: str, args, kwargs):
        act = self.__actions__.get(action_name)
        if act is None:
            raise AttributeError(f"{type(self).__name__} has no action {action_name!r}")
        self.logger.info(f"Invoking {action_name}")
        kwargs = dict(kwargs or {})
        if action_name == "stop":
            kwargs["_sender_id"] = peer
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

    async def _invoke(self, peer: str, req_id: str, msg: Tuple):
        """Run one call ``(action_name, args, kwargs)`` and reply, with ``ok=False`` and the
        error if it raised."""
        action_name, args, kwargs = msg
        async with self._free_slots:
            try:
                result = await self._execute(peer, req_id, action_name, args or (), kwargs)
            except Exception as e:
                self.logger.error(f"{action_name} failed: {e!r}")
                self._reply(peer, action_name, error_info(e), req_id, False)
                return
            if action_name != "stop":  # `_finalize_stop` sends the stop reply
                self._reply(peer, action_name, result, req_id, True)

    async def _finalize_stop(
        self, peer: Optional[str], req_id: Optional[str] = None, reply: bool = True
    ):
        self.logger.info("Finalize stop started")
        current = asyncio.current_task()
        others = {t for t in self._running_tasks if t is not current}
        for t in others:
            t.cancel()
        await asyncio.gather(*others, return_exceptions=True)
        for t in (self._main_loop_task, self._orphan_task):
            if t is not None and t is not current:
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)
        await self.on_stop()
        if reply and peer is not None:
            self._reply(peer, "stop", None, req_id, True)
            await self._endpoint.flush(self._send_timeout * self._send_retries)
        await self._endpoint.close()
        self.logger.info("Connection closed")
        self._stop.set()

    async def _wait_stopped(self):
        await self._stop.wait()
        for t in (self._main_loop_task, self._orphan_task):
            if t is not None and t is not asyncio.current_task():
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)
        self._sync_executor.shutdown(wait=False)

    @action
    async def stop(self, _sender_id: str = None, _req_id: str = None):
        await self._finalize_stop(_sender_id, _req_id)

    async def on_start(self):
        pass

    async def on_stop(self):
        pass

    def create_task(
        self,
        task_id: str,
        nnodes: int,
        ppn: int,
        **kwargs: Unpack[TaskKwargs],
    ) -> Task:
        return Task(task_id=task_id, nnodes=nnodes, ppn=ppn, executable=self, **kwargs)


def actor(fn: Callable) -> Type[Actor]:
    """An `Actor` class with one action, ``call``, that runs ``fn``. Build it with a
    connection: ``actor(fn)(conn=c)`` (its name defaults to ``fn.__name__``)."""

    class _FnActor(Actor):
        def __init__(self, conn, name: str = fn.__name__, **kwargs):
            super().__init__(name, conn, **kwargs)

        @action
        def call(self, *args: Any) -> Any:
            return fn(*args)

    _FnActor.__name__ = fn.__name__
    _FnActor.__qualname__ = fn.__qualname__
    return _FnActor
