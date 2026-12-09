"""The ZMQ IOProcesses: ROUTER / DEALER sockets, their options and frame layouts.

The sockets are plain (sync) pyzmq sockets driven by the event loop (`_LoopSocket`), not
`zmq.asyncio` ones: its futures and event re-check callbacks cost about 40 us per hop.
"""

import asyncio
from collections import deque
from typing import List, Optional, Union

from ..io_process import IOProcess


class _LoopSocket:
    """One sync pyzmq socket, driven by the running loop: sends and receives are ``NOBLOCK``
    calls, and the loop watches the socket's FD to learn when to try again.

    libzmq's FD only *signals a change* (read ``EVENTS`` to learn what), and any call on the
    socket can consume that signal. A socket has one receiver, so a message that comes while
    nobody waits just stays in libzmq's queue: `recv` always tries before it waits. What can be
    lost is a wake-up: a send can clear the signal of a message that came in while the receiver
    waits. So `_check` (read ``EVENTS``, act on it) runs whenever the FD fires, once later in
    the loop iteration after sends (`_check_soon`), and after a receive only if sends are queued
    (their ``POLLOUT`` signal). Reading ``EVENTS`` makes libzmq check its mailbox, a system
    call, so it is kept off the send path.
    """

    def __init__(self, sock):
        import zmq

        self._zmq = zmq
        self._sock = sock
        self._loop = asyncio.get_running_loop()
        self._fd = sock.getsockopt(zmq.FD)
        self._waiter: Optional[asyncio.Future] = None  # the one receiver, while it waits
        self._pending = deque()  # (frames, future): sends waiting for room, oldest first
        self._check_scheduled = False  # a `_check` is due later in this loop iteration
        self._loop.add_reader(self._fd, self._check)

    def _check(self) -> None:
        """Read ``EVENTS`` and act on it: send what is queued while there is room, wake the
        waiting receiver if a message is there. Sending touches the socket, so read again."""
        zmq = self._zmq
        while not self._sock.closed:
            events = self._sock.getsockopt(zmq.EVENTS)
            sent = bool(events & zmq.POLLOUT and self._pending) and self._flush()
            if events & zmq.POLLIN and self._waiter is not None and not self._waiter.done():
                self._waiter.set_result(None)  # only a wake-up: `recv` receives
            if not sent:
                return

    def _flush(self) -> bool:
        """Send queued messages from the head until the queue is empty or the socket is full.
        Whether the socket was touched."""
        zmq = self._zmq
        touched = False
        while self._pending:
            frames, fut = self._pending[0]
            if fut.done():  # cancelled while queued
                self._pending.popleft()
                continue
            try:
                self._sock.send_multipart(frames, zmq.NOBLOCK)
            except zmq.Again:
                break
            except zmq.ZMQError as e:
                fut.set_exception(e)
            else:
                fut.set_result(None)
            self._pending.popleft()
            touched = True
        return touched

    def send(self, frames: List) -> asyncio.Future:
        """Send now if nothing is queued and there is room: an already-done future (failed on
        an error such as ``EHOSTUNREACH``). Else queue it, in order; `_check` sends it when
        libzmq reports room, and resolves the future then."""
        zmq = self._zmq
        fut = self._loop.create_future()
        if self._pending:
            self._pending.append((frames, fut))
        else:
            try:
                self._sock.send_multipart(frames, zmq.NOBLOCK)
                fut.set_result(None)
            except zmq.Again:  # full: high-water mark, or ROUTER_MANDATORY with a full peer
                self._pending.append((frames, fut))
            except zmq.ZMQError as e:
                fut.set_exception(e)
        self._check_soon()
        return fut

    def _check_soon(self) -> None:
        """After a send: the send may have consumed the signal of a message that came in while
        the receiver waits, or sends are queued. Check once, later in this loop iteration, for
        every send made in it: the message goes out first (reading ``EVENTS`` can cost a system
        call). With no receiver waiting and nothing queued there is nothing to miss: the next
        `recv` tries first."""
        if self._check_scheduled:
            return
        if (self._waiter is None or self._waiter.done()) and not self._pending:
            return
        self._check_scheduled = True
        self._loop.call_soon(self._deferred_check)

    def _deferred_check(self) -> None:
        self._check_scheduled = False
        self._check()

    async def recv(self) -> List[bytes]:
        """The next message: taken at once if one is there, else after the FD wakes us."""
        zmq = self._zmq
        while True:
            try:
                frames = self._sock.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                # No check needed: a failed NOBLOCK recv has just emptied libzmq's mailbox,
                # so a message arriving after it makes the FD fire, and `_check` wakes us.
                self._waiter = self._loop.create_future()
                try:
                    await self._waiter
                finally:
                    self._waiter = None
                continue
            if self._pending:
                self._check()  # the recv may have consumed their POLLOUT signal
            return frames

    def close(self) -> None:
        """Stop watching the FD (before the socket closes) and cancel what still waits."""
        self._loop.remove_reader(self._fd)
        for _, fut in self._pending:
            fut.cancel()
        self._pending.clear()
        if self._waiter is not None:
            self._waiter.cancel()


class ZMQRouterIOProcess(IOProcess):
    """The ROUTER socket: options, bind (with retry on a taken port) and frame layout."""

    server = True

    def __init__(self, *args, address: str, lightweight: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._address = address
        self._lightweight = lightweight
        self._context = None
        self._socket = None
        self._io: Optional[_LoopSocket] = None

    def kwargs(self):
        return {**super().kwargs(), "address": self._address, "lightweight": self._lightweight}

    @property
    def address(self) -> str:
        return self._address

    async def _raw_open(self) -> None:
        import random

        import zmq

        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.ROUTER)
        self._socket.setsockopt(zmq.IDENTITY, f"{self._identity}:{self._secret_id}".encode())

        if self._lightweight:
            self._context.set(zmq.IO_THREADS, 1)
            self._socket.setsockopt(zmq.SNDHWM, 100)
            self._socket.setsockopt(zmq.RCVHWM, 100)
            self._socket.setsockopt(zmq.SNDTIMEO, 100)
        else:
            self._context.set(zmq.IO_THREADS, 4)
            self._socket.setsockopt(zmq.SNDHWM, 10000)
            self._socket.setsockopt(zmq.RCVHWM, 10000)
            self._socket.setsockopt(zmq.HEARTBEAT_IVL, 5000)
            self._socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, 15000)
            self._socket.setsockopt(zmq.HEARTBEAT_TTL, 15000)
            self._socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE, 1)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 10)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 5)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_CNT, 3)

        try:
            self._socket.bind(f"tcp://{self._address}")
        except zmq.error.ZMQError as e:
            if "Address already in use" in str(e):
                max_attempts = 10
                for attempt in range(max_attempts):
                    try:
                        port = int(self._address.split(":")[-1]) + random.randint(1, 1000)
                        self._address = f"{self._address.rsplit(':', 1)[0]}:{port}"
                        self._socket.bind(f"tcp://{self._address}")
                        break
                    except zmq.error.ZMQError as retry_error:
                        if (
                            "Address already in use" in str(retry_error)
                            and attempt < max_attempts - 1
                        ):
                            continue
                        else:
                            raise retry_error
            else:
                raise e
        endpoint = self._socket.getsockopt(zmq.LAST_ENDPOINT).decode()
        self._address = endpoint.replace("tcp://", "")
        self._io = _LoopSocket(self._socket)
        self.logger.info(f"Server bound to {self._address}")

    async def _raw_close(self) -> None:
        import zmq

        if self._io is not None:  # stop watching its FD before the socket closes
            self._io.close()
            self._io = None
        if self._socket:
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.close()
            self._socket = None
        if self._context:
            self._context.term()
            self._context = None

    def _raw_send(
        self,
        data: Union[bytes, List[bytes]],
        msg_id: Optional[bytes] = None,
        target_id: Optional[str] = None,
    ) -> asyncio.Future:
        """Send frames via ZMQ Router: an already-done future unless the socket is full
        (`_LoopSocket.send`).

        Sends: [target_id, identity_frame, msg_id(16B)?, *data_frames]
        """
        frames = [target_id.encode(), f"{self._identity}:{self._secret_id}".encode()]
        if msg_id is not None:
            frames.append(msg_id)
        if isinstance(data, list):
            frames.extend(data)
        else:
            frames.append(data)
        return self._io.send(frames)

    async def _raw_recv(self) -> List[bytes]:
        """Receive frames via ZMQ Router.

        Returns: [dealer_routing_id, msg_id(16B)?, *data_frames]
        ZMQ prepends the dealer's routing id automatically.
        """
        return await self._io.recv()


class ZMQDealerIOProcess(IOProcess):
    """The DEALER socket: options, connect and frame layout."""

    server = False

    def __init__(self, *args, remote_address: str, lightweight: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._remote_address = remote_address
        self._lightweight = lightweight
        self._context = None
        self._socket = None
        self._io: Optional[_LoopSocket] = None
        self._monitor = None
        self._monitor_io: Optional[_LoopSocket] = None

    def kwargs(self):
        return {
            **super().kwargs(),
            "remote_address": self._remote_address,
            "lightweight": self._lightweight,
        }

    @property
    def address(self) -> Optional[str]:
        return None

    @property
    def provides_peer_liveness(self) -> bool:
        """Non-lightweight dealers set ZMTP heartbeats, so libzmq drops a session whose peer
        died, hung or was cut off; a socket monitor reports it (`_raw_watch_peer`)."""
        return not self._lightweight

    async def _raw_watch_peer(self) -> None:
        import zmq
        from zmq.utils.monitor import parse_monitor_message

        try:
            while True:
                event = parse_monitor_message(await self._monitor_io.recv())["event"]
                if event == zmq.EVENT_CONNECTED:
                    self._peer_up()
                elif event == zmq.EVENT_DISCONNECTED:
                    self._peer_down()
        finally:
            self._close_monitor()

    def _close_monitor(self) -> None:
        import zmq

        if self._monitor is None:
            return
        if self._monitor_io is not None:  # stop watching its FD before it closes
            self._monitor_io.close()
            self._monitor_io = None
        try:
            self._socket.disable_monitor()
        except zmq.ZMQError:
            pass
        self._monitor.close(linger=0)
        self._monitor = None

    async def _raw_open(self) -> None:
        import zmq

        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.DEALER)
        self._socket.setsockopt(zmq.IDENTITY, f"{self._identity}:{self._secret_id}".encode())

        if self._lightweight:
            self._context.set(zmq.IO_THREADS, 1)
            self._socket.setsockopt(zmq.SNDHWM, 100)
            self._socket.setsockopt(zmq.RCVHWM, 100)
        else:
            self._context.set(zmq.IO_THREADS, 4)
            self._socket.setsockopt(zmq.SNDHWM, 10000)
            self._socket.setsockopt(zmq.RCVHWM, 10000)
            self._socket.setsockopt(zmq.HEARTBEAT_IVL, 5000)
            self._socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, 15000)
            self._socket.setsockopt(zmq.HEARTBEAT_TTL, 15000)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE, 1)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 10)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 5)
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_CNT, 3)

        if self.provides_peer_liveness:  # before connect, so the first CONNECTED is seen
            self._monitor = self._socket.get_monitor_socket(
                zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED
            )
            self._monitor_io = _LoopSocket(self._monitor)
        self._socket.connect(f"tcp://{self._remote_address}")
        self._io = _LoopSocket(self._socket)
        self.logger.info(f"Connected to {self._remote_address}")

    async def _raw_close(self) -> None:
        import zmq

        self._close_monitor()
        if self._io is not None:  # stop watching its FD before the socket closes
            self._io.close()
            self._io = None
        if self._socket:
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.close()
            self._socket = None
        if self._context:
            self._context.term()
            self._context = None

    def _raw_send(
        self,
        data: Union[bytes, List[bytes]],
        msg_id: Optional[bytes] = None,
        target_id: Optional[str] = None,
    ) -> asyncio.Future:
        """Send frames via ZMQ Dealer (see `ZMQRouterIOProcess._raw_send`).

        Sends: [msg_id(16B)?, *data_frames]
        """
        frames = [msg_id] if msg_id is not None else []
        if isinstance(data, list):
            frames.extend(data)
        else:
            frames.append(data)
        return self._io.send(frames)

    async def _raw_recv(self) -> List[bytes]:
        """Receive frames via ZMQ Dealer.

        Returns: [identity_frame, msg_id(16B)?, *data_frames]
        ZMQ strips the routing id; the first frame is the sender's identity.
        """
        return await self._io.recv()


__all__ = ["ZMQDealerIOProcess", "ZMQRouterIOProcess"]
