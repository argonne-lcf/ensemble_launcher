"""`OnlineVLLMPool`: an `ActorPool` of OpenAI-compatible servers behind one HTTP router."""

import asyncio
import copy
import socket
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type, Union

from ensemble_launcher.comm.pipe import ClientConnection, ServerConnection, get_hsn_ip_cli
from ensemble_launcher.ensemble.actor import Actor, action
from ensemble_launcher.ensemble.actor_pool import ActorPool, Member

from . import copy_model
from .copy_model import SyncTool
from .vllm_inference import OnlineVLLMInference

if TYPE_CHECKING:
    from ensemble_launcher.config import MPIConfig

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

    ``actor_class`` follows `OnlineVLLMInference`: it takes ``model``, ``cache_dir`` and
    ``autostart`` (the pool passes False), and has the actions ``start_server(cache_dir)``
    (returns ``host:port``), ``get_host`` and ``get_address``. ``actor_kwargs`` must have
    ``model`` and ``cache_dir``. ``get_address`` on the pool gives the router; ``call_all("get_address")`` gives every server. A ``port`` in
    ``actor_kwargs["server_args"]`` is dropped: each child takes a free port.
    ``router_host``: default this host's HSN IP (else its hostname's IP);
    ``router_port=0``: a free port. ``request_timeout``: per forwarded request (None: no
    limit).

    **Weight staging** (``stage_weights``, default on). The pool starts each child's server
    itself, after the child is up:

    1. at start, the pool copies the model from ``actor_kwargs["cache_dir"]`` (shared
       filesystem) to ``node_local_cache`` on its own node (``sync_tool``: ``rsync``, or
       ``dsync`` with ``sync_np`` ranks), while the first children launch;
    2. a child is up: the pool asks its host (``get_host``) and, unless that host already has
       the weights, queues it; one loop copies from the pool's node to every queued host in
       one MPI job (`copy_model.ascatter_to_hosts`, ``mpi_config``), so children coming up
       together share a copy, and a host is copied to once;
    3. ``start_server(cache_dir=node_local_cache)``; then the child takes requests.

    A failed copy doesn't fail the child: it starts from the shared ``cache_dir`` (and a later
    child on that host tries the copy again). With ``stage_weights=False``, step 3 only, from
    the shared ``cache_dir``.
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
        stage_weights: bool = True,
        node_local_cache: str = "/tmp/model_cache",
        sync_tool: SyncTool = "rsync",
        sync_np: int = 16,
        mpi_config: Optional["MPIConfig"] = None,
        scatter_chunk_size: int = 100 * 1024 * 1024,
        **kwargs,
    ):
        if "get_address" not in actor_class.__actions__:
            raise TypeError(f"{actor_class.__name__} has no get_address action")
        copy_model._check_sync_tool(sync_tool)
        actor_kwargs = copy.deepcopy(actor_kwargs)
        server_args = actor_kwargs.get("server_args") or {}
        dropped_port = server_args.pop("port", None)
        assert "model" in actor_kwargs, "actor_kwargs needs model"
        assert "cache_dir" in actor_kwargs, "actor_kwargs needs cache_dir"
        actor_kwargs["autostart"] = False  # the pool starts each server (`start_server`)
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

        # Weight staging (see the class docstring).
        self._stage_weights = stage_weights
        self._model = actor_kwargs["model"]
        self._cache_dir = actor_kwargs["cache_dir"]
        self._node_local_cache = node_local_cache
        self._sync_tool = sync_tool
        self._sync_np = sync_np
        self._mpi_config = mpi_config
        self._scatter_chunk_size = scatter_chunk_size
        self._pool_host: Optional[str] = None
        self._pool_copy: Optional[asyncio.Task] = None  # cache_dir -> this node
        # One future per host, made when the host is first queued: pending while it waits
        # or is copied to, done once it has the weights. A failed copy removes it (retry).
        self._host_copies: Dict[str, asyncio.Future] = {}
        self._stage_queue: Optional[asyncio.Queue] = None  # hosts waiting for a copy
        self._stager: Optional[asyncio.Task] = None  # `_stage_loop`, for the pool's life

    # ------------------------------------------------------------------ #
    #  Members                                                             #
    # ------------------------------------------------------------------ #

    async def _on_member_ready(self, m: Member) -> None:
        """A child is up: copy the weights to its node (if staging), start its server, learn
        its address. Raising retires it."""
        cache_dir = None  # the child's own cache_dir (shared filesystem)
        if self._stage_weights:
            host = await self._child_handle.call_action("get_host", actor_id=m.actor_id)
            try:
                await self._stage(host)
                cache_dir = self._node_local_cache
            except Exception as e:
                self.logger.warning(
                    f"{m.name}: copying the weights to {host} failed ({e!r}); "
                    "it starts from the shared cache_dir"
                )
        address = await self._child_handle.call_action(
            "start_server", kwargs={"cache_dir": cache_dir}, actor_id=m.actor_id
        )
        self._addresses[m.name] = address
        self.logger.info(f"{m.name} serves at {address}")

    def _on_member_removed(self, m: Member) -> None:
        self._addresses.pop(m.name, None)

    # ------------------------------------------------------------------ #
    #  Start                                                               #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    #  Weight staging                                                      #
    # ------------------------------------------------------------------ #

    async def _copy_to_pool(self) -> None:
        """Copy the model from the shared ``cache_dir`` to this node's ``node_local_cache``."""
        await asyncio.to_thread(
            copy_model.sync_to_root,
            self._model,
            self._cache_dir,
            self._node_local_cache,
            np=self._sync_np,
            tool=self._sync_tool,
            logger=self.logger,
        )

    async def _scatter(self, hosts: List[str]) -> None:
        """Copy the model from this node's ``node_local_cache`` to the same path on ``hosts``."""
        await copy_model.ascatter_to_hosts(
            self._model,
            self._node_local_cache,
            self._pool_host,
            hosts,
            mpi_config=self._mpi_config,
            chunk_size=self._scatter_chunk_size,
            logger=self.logger,
        )

    async def _stage(self, host: str) -> None:
        """Wait until ``host`` has the weights in ``node_local_cache``. Raises if the copy
        failed."""
        await asyncio.shield(self._pool_copy)  # the source first (raises if it failed)
        if host == self._pool_host:
            return
        fut = self._host_copies.get(host)
        if fut is None:  # the first child on this host: queue it
            fut = asyncio.get_running_loop().create_future()
            self._host_copies[host] = fut
            self._stage_queue.put_nowait(host)
        # Shielded: a child retired mid-setup doesn't cancel the copy others wait on.
        await asyncio.shield(fut)

    async def _stage_loop(self) -> None:
        """For the pool's life: wait for a host, take every other host already queued, copy
        to all of them in one job, settle their futures. Hosts queued meanwhile go next."""
        while True:
            hosts = [await self._stage_queue.get()]
            while not self._stage_queue.empty():
                hosts.append(self._stage_queue.get_nowait())
            try:
                await self._scatter(hosts)
            except Exception as e:
                self.logger.warning(f"copying the weights to {hosts} failed: {e!r}")
                for h in hosts:
                    fut = self._host_copies.pop(h)  # a later child there tries again
                    fut.set_exception(e)
                    fut.exception()  # retrieved: no "never retrieved" warning if unawaited
            else:
                self.logger.info(f"weights copied to {hosts}")
                for h in hosts:
                    self._host_copies[h].set_result(None)

    def _start_staging(self) -> None:
        self._pool_host = socket.gethostname()
        self._stage_queue = asyncio.Queue()
        self._pool_copy = asyncio.create_task(self._copy_to_pool())
        # Its failure is read by `_stage`; mark it retrieved so it is never reported unread.
        self._pool_copy.add_done_callback(lambda t: t.cancelled() or t.exception())
        self._stager = asyncio.create_task(self._stage_loop())
        self.logger.info(
            f"staging {self._model}: {self._cache_dir} -> {self._node_local_cache} on "
            f"{self._pool_host} ({self._sync_tool}), then to each new child's node"
        )

    async def _stop_staging(self) -> None:
        """Cancel the copy loop (killing a copy job in flight) and the pool's own copy (an
        rsync/dsync already running in its thread finishes by itself)."""
        tasks = [t for t in (self._stager, self._pool_copy) if t is not None and not t.done()]
        self._stager = None
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ------------------------------------------------------------------ #
    #  Start                                                               #
    # ------------------------------------------------------------------ #

    async def on_start(self):
        if self._stage_weights:
            self._start_staging()  # the pool's copy runs while the first children launch
        else:
            self.logger.info("no weight staging: children start from their own cache_dir")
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
        await self._stop_staging()
        await super().stop(_sender_id, _req_id)  # then retire children, teardown, finalize

    async def on_stop(self):
        # `_finalize_stop` runs this on every end: after `stop` (router already closed: a
        # no-op) and when the pool stops by itself (orphan rule), where `stop` never ran.
        await self._close_router()
        await self._stop_staging()
        await super().on_stop()
