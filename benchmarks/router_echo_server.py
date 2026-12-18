"""The echo server children of `benchmark_online_vllm_pool.py`, in a module of their own:
the cluster's process pool loads a task's actor by reference, so its class must be
importable (not defined in the benchmark's ``__main__``)."""

import socket

from ensemble_launcher.ensemble import Actor, action


class EchoServer(Actor):
    """An aiohttp server on 127.0.0.1 that answers every request with its body, or with
    ``x-response-size`` bytes when the request has that header."""

    def __init__(self, name, conn, **kwargs):
        super().__init__(name, conn, run_in_executor=False, **kwargs)
        self._port = None
        self._runner = None

    async def _handle(self, request):
        from aiohttp import web

        body = await request.read()
        size = request.headers.get("x-response-size")
        if size is not None:
            body = b"x" * int(size)
        return web.Response(body=body, content_type="application/octet-stream")

    async def on_start(self):
        from aiohttp import web

        app = web.Application(client_max_size=1 << 30)
        app.router.add_route("*", "/{path:.*}", self._handle)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await self._runner.setup()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.setblocking(False)
        self._port = sock.getsockname()[1]
        await web.SockSite(self._runner, sock, backlog=1024).start()

    async def on_stop(self):
        if self._runner is not None:
            await self._runner.cleanup()

    @action
    def get_address(self):
        return f"127.0.0.1:{self._port}"
