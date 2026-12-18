"""Actor classes for the actor and pool tests, in their own module so spawned processes
(and cluster workers) can import them."""

import asyncio
import json
import socket
import time

import cloudpickle

from ensemble_launcher.ensemble.actor import Actor, action


class WorkActor(Actor):
    @action
    def add(self, a, b):
        return a + b

    @action
    def echo_after(self, x, delay):
        time.sleep(delay)  # sync: runs in the executor, the loop stays free
        return x

    @action
    async def slow(self, t):
        await asyncio.sleep(t)
        return t

    @action
    def fail(self, message):
        raise ValueError(message)

    @action
    async def freeze(self, t):
        time.sleep(t)  # blocks the actor's loop: no heartbeat answers meanwhile
        return t


class EchoHTTPActor(Actor):
    """A stand-in for an online inference server: an aiohttp server on 127.0.0.1 that
    echoes each request as JSON with the actor's name (status 201, header
    ``x-echo-actor``). ``/stream?n=&delay=`` sends ``n`` lines ``delay`` apart;
    ``/slow?t=`` answers after ``t`` seconds."""

    def __init__(self, name, conn, **kwargs):
        super().__init__(name, conn, run_in_executor=False, **kwargs)
        self._port = None
        self._runner = None

    async def _handle(self, request):
        from aiohttp import web

        headers = {"x-echo-actor": self._name}
        if request.path == "/stream":
            n, delay = int(request.query["n"]), float(request.query["delay"])
            response = web.StreamResponse(headers=headers)
            await response.prepare(request)
            for i in range(n):
                await response.write(f"{i}\n".encode())
                await asyncio.sleep(delay)
            await response.write_eof()
            return response
        if request.path == "/slow":
            await asyncio.sleep(float(request.query["t"]))
        echo = {
            "actor": self._name,
            "method": request.method,
            "path": request.path,
            "raw_path": request.raw_path.split("?", 1)[0],
            "query": request.query_string,
            "headers": {k.lower(): v for k, v in request.headers.items()},
            "body": (await request.read()).decode(),
        }
        return web.Response(status=201, text=json.dumps(echo), headers=headers)

    async def on_start(self):
        from aiohttp import web

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self._handle)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await self._runner.setup()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.setblocking(False)
        self._port = sock.getsockname()[1]
        await web.SockSite(self._runner, sock).start()

    async def _stop_http(self):
        runner, self._runner = self._runner, None
        if runner is not None:
            await runner.cleanup()

    @action
    async def drop_http(self):
        """Stop only the HTTP server (the actor stays up)."""
        await self._stop_http()

    @action
    def get_address(self):
        return f"127.0.0.1:{self._port}"

    @action
    def ping(self):
        return "pong"

    async def on_stop(self):
        await self._stop_http()


def run_pickled(blob: bytes) -> None:
    """Process target: unpickle an actor and run it."""
    cloudpickle.loads(blob)()
