"""Connections: a front end (`AsyncConnection`) plus an `IOProcess` that owns the socket.

This module holds the transport-independent front ends; each transport has its own
``<transport>_connection.py`` (front ends) and ``<transport>_io_process.py`` (IOProcesses).

The front end is the API the rest of the code uses -- ``open`` / ``send`` / ``recv`` / state /
expected remotes. It knows nothing about sockets or ACKs: it holds one end of a two-way queue
to the IOProcess; ``send`` puts a request on it and awaits its result, ``recv`` reads messages
the IOProcess put on it. The IOProcess (``io_process.py``) runs on the same event loop, or -- with
``io_process=True`` and ``req_res=True`` on the ZMQ connections -- in its own process, so a busy
event loop can't delay ACKs.
"""

import asyncio
import threading
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Type, TypeVar, Union

from pydantic import BaseModel, Field

from ensemble_launcher.logging import setup_logger

from .io_process import (
    _ACK,  # noqa: F401  (re-exported for older imports)
    IOProcess,
    LocalIOQueue,
    SenderRule,
    decode_identity,
    start_io_process,
)

T = TypeVar("T", bound="AsyncConnectionState")


class IdentityVerificationError(Exception):
    pass


class AsyncConnectionState(BaseModel):
    transport_type: str
    identity: str
    secret_id: str
    req_res: bool = False

    def serialize(self, *args, **kwargs) -> str:
        return self.model_dump_json(*args, **kwargs)

    @classmethod
    def deserialize(cls: Type[T], data: str) -> T:
        return cls.model_validate_json(data)


class ServerConnectionState(AsyncConnectionState):
    address: Optional[str] = None
    expected_remotes: Dict[str, str] = Field(default_factory=dict)


class ClientConnectionState(AsyncConnectionState):
    address: Optional[str] = None
    remote_address: Optional[str] = None
    remote_identity: Optional[str] = None
    remote_secret_id: Optional[str] = None


class AsyncConnection(ABC):
    """The front end: puts requests on its IOProcess's input queue and listens to its output
    queue. Subclasses say how to build their IOProcess (`_make_io`)."""

    transport_type: str = ""
    # Whether this connection's IOProcess can be spawned in its own process.
    supports_io_process: bool = False

    def __init__(
        self,
        identity: str,
        secret_id: str,
        req_res: bool = False,
        io_process: bool = False,
    ):
        self._identity = identity
        self._secret_id = secret_id
        self._is_open = False
        self._req_res = req_res
        self._io_process = io_process
        self._msg_queue: asyncio.Queue = None
        self._data_route: Optional[asyncio.Queue] = None  # where ("data", frames) lands
        self._loop: asyncio.AbstractEventLoop = None
        self._loop_thread: threading.Thread = None
        self.logger = None
        # The IOProcess and our end of the queue to it.
        self._q = None
        self._io_task: Optional[asyncio.Task] = None  # in process
        self._proc = None  # out of process
        self._io_paths: List[str] = []
        self._listen_task: Optional[asyncio.Task] = None
        self._pending: Dict[int, asyncio.Future] = {}  # req_id -> send result
        self._req_counter = 0
        # Peer liveness, when the IOProcess's transport provides it (see `peer_liveness`).
        # Always opposite; only this connection sets them. Made in `open()`.
        self._peer_liveness = False
        self.peer_connected: Optional[asyncio.Event] = None
        self.peer_lost: Optional[asyncio.Event] = None

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def identity(self):
        return self._identity

    @property
    def secret_id(self):
        return self._secret_id

    @property
    def peer_liveness(self) -> bool:
        """Whether ``peer_connected`` / ``peer_lost`` can ever change: the transport reports
        its peer coming and going (`IOProcess.provides_peer_liveness`). Known once open."""
        return self._peer_liveness

    @property
    def out_of_process(self) -> bool:
        """The IOProcess runs in its own process (only req_res connections that support it)."""
        return self._io_process and self._req_res and self.supports_io_process

    # ------------------------------------------------------------------ #
    #  Open / close                                                        #
    # ------------------------------------------------------------------ #

    async def open(self, routes: Optional[Dict[str, asyncio.Queue]] = None) -> None:
        """Start the IOProcess. ``routes`` (default ``{"data": <this connection's queue>}``)
        say where received items land: give your own queue to get ``("data", frames)``
        items on it directly (``recv()`` then reads nothing)."""
        self._loop = asyncio.get_running_loop()
        self._msg_queue = asyncio.Queue()
        self._pending = {}
        self.logger = setup_logger(
            name=f"connection-{self.identity}",
            subdir="connections",
        )
        routes = routes or {"data": self._msg_queue}
        self._data_route = routes["data"]
        io = self._make_io()
        self._peer_liveness = bool(io.provides_peer_liveness)
        self.peer_connected, self.peer_lost = asyncio.Event(), asyncio.Event()
        if self.out_of_process:
            self._proc, self._q, self._io_paths = await start_io_process(
                io, routes=routes  # data skips _listen
            )
        else:
            io.logger = self.logger
            self._q, io_q = LocalIOQueue.pair(
                a_routes=routes,  # data skips _listen
                b_routes={"send": io.send_requests},  # sends skip _input_loop
            )
            await self._q.open()
            await io_q.open()
            self._io_task = self._loop.create_task(io.run(io_q))
        address = await self._wait_ready(timeout=60.0)
        self._on_started(address)
        self._is_open = True
        self._listen_task = self._loop.create_task(self._listen())
        if self._io_task is not None:
            self._io_task.add_done_callback(self._on_io_task_done)

    async def _wait_ready(self, timeout: float) -> Optional[str]:
        """Wait for the IOProcess's ``ready``; raise if it died first."""
        deadline = self._loop.time() + timeout
        while self._loop.time() < deadline:
            item = await self._q.get(timeout=0.5)
            if item is not None:
                if item[0] == "ready":
                    return item[1]
                continue
            if self._io_task is not None and self._io_task.done():
                await self._teardown_io()
                self._io_task.result()  # raises what the IOProcess raised
                raise RuntimeError(f"{self.identity}: IOProcess ended before it was ready")
            if self._proc is not None and not self._proc.is_alive():
                code = self._proc.exitcode
                await self._teardown_io()
                raise RuntimeError(f"{self.identity}: IOProcess exited ({code}) before ready")
        await self._teardown_io()
        raise TimeoutError(f"{self.identity}: IOProcess not ready after {timeout}s")

    async def close(self):
        if self._q is None:
            return
        self._is_open = False
        try:
            self._q.put_nowait(("control", "close", ()))
        except Exception:
            pass
        if self._io_task is not None and not self._io_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._io_task), timeout=5.0)
            except (asyncio.TimeoutError, TimeoutError, Exception):
                self._io_task.cancel()
        if self._proc is not None:
            for _ in range(100):  # up to 5 s
                if not self._proc.is_alive():
                    break
                await asyncio.sleep(0.05)
            if self._proc.is_alive():
                self._proc.terminate()
                await asyncio.to_thread(self._proc.join, 1.0)
        await self._teardown_io()

    async def _teardown_io(self) -> None:
        if self._listen_task is not None:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except (asyncio.CancelledError, Exception):
                pass
            self._listen_task = None
        self._fail_pending()
        if self._q is not None:
            await self._q.close()
            self._q = None
        import os

        for path in self._io_paths:
            try:
                os.unlink(path)
            except OSError:
                pass
        self._io_paths = []

    # ------------------------------------------------------------------ #
    #  What the IOProcess puts on the queue                                #
    # ------------------------------------------------------------------ #

    async def _listen(self) -> None:
        """Send results resolve their futures; out of process, also notice the IOProcess
        dying. Received messages don't pass here: the queue routes them to the data route."""
        timeout = 1.0 if self._proc is not None else None
        while True:
            item = await self._q.get(timeout=timeout)
            if item is None:
                if self._proc is not None and not self._proc.is_alive():
                    self._on_io_dead(f"IOProcess exited ({self._proc.exitcode})")
                    return
                continue
            kind = item[0]
            if kind == "data":  # only from a queue that doesn't route data
                self._data_route.put_nowait(item)
            elif kind == "sent":
                fut = self._pending.pop(item[1], None)
                if fut is not None and not fut.done():
                    fut.set_result(item[2])
            elif kind == "peer":
                self._set_peer(item[1])

    def _set_peer(self, alive: bool) -> None:
        if self.logger is not None:
            self.logger.info(f"{self.identity}: peer {'connected' if alive else 'lost'}")
        (self.peer_connected if alive else self.peer_lost).set()
        (self.peer_lost if alive else self.peer_connected).clear()

    def _on_io_task_done(self, task: asyncio.Task) -> None:
        if self._is_open and not task.cancelled():
            exc = task.exception()
            self._on_io_dead(f"IOProcess ended: {exc!r}" if exc else "IOProcess ended")

    def _on_io_dead(self, why: str) -> None:
        if self.logger is not None:
            self.logger.error(f"{self.identity}: {why}")
        self._is_open = False
        self._fail_pending()
        if self.peer_lost is not None:  # no IOProcess, no peer
            self._set_peer(False)

    def _fail_pending(self) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_result(False)
        self._pending.clear()

    # ------------------------------------------------------------------ #
    #  API                                                                 #
    # ------------------------------------------------------------------ #

    async def recv(self, timeout: Optional[float] = None) -> List[bytes]:
        item = await asyncio.wait_for(self._msg_queue.get(), timeout=timeout)
        return item[1]  # ("data", frames)

    async def send(
        self,
        msg: Union[bytes, List[bytes]],
        target_id: Optional[str] = None,
        timeout: float = 5.0,
        key: Optional[bytes] = None,
    ) -> bool:
        """Send ``msg``; with req_res, True once the peer ACKed it within ``timeout``. The
        IOProcess does the send and the ACK wait; this only waits for its answer. ``key``
        (16 bytes) is the wire msg id: pass the same key when resending the same message, and
        the peer forwards it only once."""
        if self._q is None or not self._is_open:
            if self.logger is not None:
                self.logger.warning(f"{self.identity}: send on a closed connection")
            return False
        self._req_counter += 1
        req_id = self._req_counter
        fut = self._loop.create_future()
        self._pending[req_id] = fut
        frames = msg if isinstance(msg, list) else [msg]
        self._q.put_nowait(("send", req_id, target_id, timeout, key, frames))
        return await fut

    def _control(self, op: str, *args) -> None:
        if self._q is not None and self._is_open:
            self._q.put_nowait(("control", op, args))

    # ---------------------- Sync wrappers ----------------------------------
    def sopen(self):
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._loop_thread.start()
        fut = asyncio.run_coroutine_threadsafe(self.open(), self._loop)
        return fut.result()

    def sclose(self):
        if self._loop and self._loop_thread:
            fut = asyncio.run_coroutine_threadsafe(self.close(), self._loop)
            fut.result()
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join(timeout=10.0)

    def srecv(self) -> List[bytes]:
        return asyncio.run_coroutine_threadsafe(self.recv(), self._loop).result()

    def ssend(self, msg: bytes, target_id: Optional[str] = None, timeout: float = 5.0):
        return asyncio.run_coroutine_threadsafe(
            self.send(msg=msg, target_id=target_id, timeout=timeout), self._loop
        ).result()

    # ----------------------- For subclasses ---------------------------------

    @abstractmethod
    def _make_io(self) -> IOProcess:
        """This connection's IOProcess, built from its fields."""

    def _on_started(self, address: Optional[str]) -> None:
        """The IOProcess is up; ``address`` is what it actually bound to (servers)."""

    @abstractmethod
    def get_state(self) -> AsyncConnectionState:
        pass

    @classmethod
    @abstractmethod
    def set_state(cls, state: AsyncConnectionState) -> "AsyncConnection":
        pass


class ServerConnection(AsyncConnection):
    def __init__(
        self,
        identity: str,
        secret_id: str,
        expected_remotes: Optional[Dict[str, str]] = None,
        req_res: bool = False,
        io_process: bool = False,
    ):
        super().__init__(
            identity=identity, secret_id=secret_id, req_res=req_res, io_process=io_process
        )
        self._expected_remotes: Dict[str, str] = dict(expected_remotes or {})
        self._unknown_sender_validator: Optional[
            Callable[[str, Optional[str]], bool]
        ] = None

    @property
    def address(self) -> Optional[str]:
        return None

    @property
    def expected_remotes(self) -> Dict[str, str]:
        return dict(self._expected_remotes)

    def add_expected_remote(self, node_id: str, secret_id: str) -> None:
        self._expected_remotes[node_id] = secret_id
        self._control("add_remote", node_id, secret_id)

    def remove_expected_remote(self, node_id: str) -> None:
        self._expected_remotes.pop(node_id, None)
        self._control("remove_remote", node_id)

    def set_unknown_sender_validator(
        self, validator: Callable[[str, Optional[str]], bool]
    ) -> None:
        """Out of process, this must be a `SenderRule` (it has to reach the IOProcess). May be
        called after ``open()``: the running IOProcess gets the new rule."""
        self._unknown_sender_validator = validator
        if self._q is not None and self._is_open:
            if self.out_of_process:
                if not isinstance(validator, SenderRule):
                    raise TypeError(
                        "An out-of-process connection needs a SenderRule as its "
                        f"unknown-sender validator, not {type(validator).__name__}"
                    )
                self._control("set_rule", validator.model_dump())
            else:
                self._control("set_rule", validator)


class ClientConnection(AsyncConnection):
    def __init__(
        self,
        identity: str,
        secret_id: str,
        remote_identity: Optional[str] = None,
        remote_secret_id: Optional[str] = None,
        req_res: bool = False,
        io_process: bool = False,
    ):
        super().__init__(
            identity=identity, secret_id=secret_id, req_res=req_res, io_process=io_process
        )
        self._remote_identity = remote_identity
        self._remote_secret_id = remote_secret_id

    @property
    def address(self) -> Optional[str]:
        return None

    @property
    def remote_address(self) -> Optional[str]:
        return None

    @property
    def remote_identity(self) -> Optional[str]:
        return self._remote_identity

    @property
    def remote_secret_id_value(self) -> Optional[str]:
        return self._remote_secret_id


__all__ = [
    "AsyncConnection",
    "AsyncConnectionState",
    "ServerConnection",
    "ServerConnectionState",
    "ClientConnection",
    "ClientConnectionState",
    "IdentityVerificationError",
    "SenderRule",
    "decode_identity",
]
