"""`OnlineVLLMPool`: an `ActorPool` of OpenAI-compatible servers behind one HTTP router."""

import asyncio
import copy
import socket
import warnings
from typing import Any, Dict, Optional, Type, Union

from ensemble_launcher.comm.pipe import ClientConnection, ServerConnection, get_hsn_ip_cli
from ensemble_launcher.ensemble.actor import Actor, action
from ensemble_launcher.ensemble.actor_pool import ActorPool, Member

from .vllm_inference import OnlineVLLMInference

# Headers that belong to one connection, not to the message: never forwarded.
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-connection",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
    }
)
# On the way to a server aiohttp sets these itself (from the URL and the body).
_NOT_FORWARDED_UP = _HOP_BY_HOP | {"host", "content-length"}

# Largest request body the router accepts (aiohttp's default is 1 MiB).
_MAX_REQUEST_BYTES = 1 << 30


def _forwardable(headers, dropped=_HOP_BY_HOP):
    return [(k, v) for k, v in headers.items() if k.lower() not in dropped]


class OnlineVLLMPool(ActorPool):
    """An ActorPool of OpenAI-compatible servers (default `OnlineVLLMInference`) behind one
    HTTP router (aiohttp server and client, on the pool's loop).

    Any request to the router (any method, path, query, headers, body) goes to a ready
    server, and its response is streamed back. Each request holds one of a child's
    ``max_inflight_per_actor`` call slots until its response is fully sent, waiting at the
    router while every slot is busy: HTTP requests are the pool's load, so
    ``AutoscaleConfig(mode="load")`` scales on them. A request whose server can't be
    reached gets a 502 (it is not retried: it may not be idempotent).

    ``actor_class`` needs a ``get_address`` action (``host:port``). ``get_address`` on the
    pool gives the router; ``call_all("get_address")`` gives every server. A ``port`` in
    ``actor_kwargs["server_args"]`` is dropped: each child takes a free port.
    ``router_host``: default this host's HSN IP (else its hostname's IP);
    ``router_port=0``: a free port. ``request_timeout``: per forwarded request (None: no
    limit).
    """

    def __init__(
        self,
        name: str,
        conn: Union[ServerConnection, ClientConnection],
        actor_kwargs: Dict[str, Any],
        task_kwargs: Dict[str, Any],
        checkpoint_dir: str,
        actor_class: Type[Actor] = OnlineVLLMInference,
        router_host: Optional[str] = None,
        router_port: int = 0,
        request_timeout: Optional[float] = None,
        **kwargs,
    ):
        if "get_address" not in actor_class.__actions__:
            raise TypeError(f"{actor_class.__name__} has no get_address action")
        actor_kwargs = copy.deepcopy(actor_kwargs)
        server_args = actor_kwargs.get("server_args") or {}
        dropped_port = server_args.pop("port", None)
        super().__init__(
            name,
            conn,
            actor_class=actor_class,
            actor_kwargs=actor_kwargs,
            task_kwargs=task_kwargs,
            checkpoint_dir=checkpoint_dir,
            **kwargs,
        )
        if dropped_port is not None:
            warnings.warn(
                f"server_args port {dropped_port} is ignored: each child takes a free port",
                stacklevel=2,
            )
        self._router_host = router_host
        self._router_port = router_port
        self._request_timeout = request_timeout
        self._router_address: Optional[str] = None
        self._addresses: Dict[str, str] = {}  # child name -> its server's host:port
        self._session = None  # aiohttp.ClientSession: the router's client
        self._runner = None  # aiohttp.web.AppRunner: the router's server

    # ------------------------------------------------------------------ #
    #  Members                                                             #
    # ------------------------------------------------------------------ #

    async def _on_member_ready(self, m: Member) -> None:
        self._addresses[m.name] = await self._child_handle.call_action(
            "get_address", actor_id=m.actor_id
        )
        self.logger.info(f"{m.name} serves at {self._addresses[m.name]}")

    def _on_member_removed(self, m: Member) -> None:
        self._addresses.pop(m.name, None)

    # ------------------------------------------------------------------ #
    #  Start                                                               #
    # ------------------------------------------------------------------ #

    async def on_start(self):
        await super().on_start()  # min_actors up, scaler running
        try:
            await self._start_router()
        except BaseException:
            await self._close_router()
            raise

    async def _start_router(self):
        import aiohttp
        from aiohttp import web

        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),  # a kept-alive connection per slot
            auto_decompress=False,  # pass bodies through as they are
            timeout=aiohttp.ClientTimeout(total=self._request_timeout),
        )
        host = self._router_host or (get_hsn_ip_cli() or socket.gethostbyname(socket.gethostname()))
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, self._router_port))
        sock.setblocking(False)
        self._router_address = f"{host}:{sock.getsockname()[1]}"

        app = web.Application(client_max_size=_MAX_REQUEST_BYTES)
        app.router.add_route("*", "/{path:.*}", self._forward)
        # `cleanup` waits up to shutdown_timeout for requests in flight, then cancels them.
        self._runner = web.AppRunner(
            app, access_log=None, shutdown_timeout=self._child_stop_timeout
        )
        await self._runner.setup()
        await web.SockSite(self._runner, sock, backlog=1024).start()
        self.logger.info(f"router listening at {self._router_address}")

    # ------------------------------------------------------------------ #
    #  Router                                                              #
    # ------------------------------------------------------------------ #

    async def _forward(self, request):
        """One request: take a free slot, send the request to that child's server as it
        came, stream the response back. The slot is held until the last byte is sent."""
        import aiohttp
        from aiohttp import web
        from yarl import URL

        body = await request.read()
        path = request.raw_path  # path and query, %-escapes kept
        async with self._use_slot() as m:
            url = URL(f"http://{self._addresses[m.name]}{path}", encoded=True)
            try:
                upstream = await self._session.request(
                    request.method,
                    url,
                    headers=_forwardable(request.headers, _NOT_FORWARDED_UP),
                    data=body,
                    allow_redirects=False,
                )
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                self.logger.warning(f"{m.name}: {request.method} {path} failed: {e!r}")
                return web.Response(status=502, text=f"upstream {m.name} failed: {e!r}")
            try:
                response = web.StreamResponse(
                    status=upstream.status,
                    reason=upstream.reason,
                    headers=_forwardable(upstream.headers),
                )
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await response.write(chunk)
                await response.write_eof()
                return response
            except aiohttp.ClientError as e:  # the server broke off mid-response
                self.logger.warning(f"{m.name}: {request.method} {path} broke off: {e!r}")
                raise
            finally:
                upstream.release()

    # ------------------------------------------------------------------ #
    #  Actions and end                                                     #
    # ------------------------------------------------------------------ #

    @action
    def get_address(self) -> Optional[str]:
        """The router's ``host:port``."""
        return self._router_address

    async def _close_router(self):
        """Stop the router: stop accepting, let requests in flight finish (up to
        ``child_stop_timeout``), cancel what is left, and close the HTTP client. Safe to
        call more than once, and before `on_start` finished."""
        runner, self._runner = self._runner, None
        if runner is not None:
            try:
                await runner.cleanup()
            except Exception as e:
                self.logger.error(f"closing the router failed: {e!r}")
            self.logger.info(f"router at {self._router_address} closed")
        session, self._session = self._session, None
        if session is not None:
            await session.close()

    @action
    async def stop(self, _sender_id: str = None, _req_id: str = None):
        await self._close_router()  # first: no new request takes a slot
        await super().stop(_sender_id, _req_id)  # then retire children, teardown, finalize

    async def on_stop(self):
        # `_finalize_stop` runs this on every end: after `stop` (router already closed: a
        # no-op) and when the pool stops by itself (orphan rule), where `stop` never ran.
        await self._close_router()
        await super().on_stop()
