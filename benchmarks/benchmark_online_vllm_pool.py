"""What does `OnlineVLLMPool`'s HTTP router cost? Children are tiny echo servers, so the
numbers are the router's overhead, not inference. Two rows, same load:

- ``direct``  client -> child servers, round robin (no router), for reference.
- ``router``  client -> router -> a child in a free call slot -> back.

Body sizes: ``--size`` (request) and ``--response-size`` (default: the request size,
i.e. an echo); each takes several values, and every request/response pair is run.

Each row: latency (one request at a time, p50 / p99 / mean) and throughput (``--window``
requests in flight, ``--ntasks`` in all). The client is one asyncio process running the
same raw-asyncio HTTP/1.1 client for both rows: one keep-alive connection per request in
flight, no HTTP library, so the client costs little next to what is measured.

A local cluster (one worker node) runs the pool; the pool runs ``--actors`` echo children
with ``max_inflight_per_actor=--window``, so the router never waits for a slot.

    python benchmarks/benchmark_online_vllm_pool.py
    python benchmarks/benchmark_online_vllm_pool.py --actors 4 --window 128 --size 4096
    python benchmarks/benchmark_online_vllm_pool.py --size 100 4096 --response-size 100 65536
"""

import argparse
import asyncio
import logging
import multiprocessing as mp
import os
import shutil
import socket
import statistics
import tempfile
import time

from router_echo_server import EchoServer

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.config import LauncherConfig, SystemConfig
from ensemble_launcher.ensemble import AutoscaleConfig
from ensemble_launcher.inference import OnlineVLLMPool
from ensemble_launcher.orchestrator import AsyncWorker, ClusterClient
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList


def start_cluster(ckpt_dir, ncpus):
    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=ncpus, cpus=list(range(ncpus)))
    )
    worker = AsyncWorker(
        "bench",
        LauncherConfig(
            task_executor_name="async_processpool",
            comm_name="async_zmq",
            report_interval=100.0,
            log_level=logging.WARNING,
            cluster=True,
            checkpoint_dir=ckpt_dir,
        ),
        JobResource(resources=[sys_info], nodes=[socket.gethostname()]),
    )
    process = mp.Process(target=worker.create_an_event_loop)
    process.start()
    return process


class Conn:
    """One keep-alive HTTP/1.1 connection, raw asyncio streams: much cheaper than an HTTP
    library, so the client is not what limits the rows. Reads content-length and chunked
    responses."""

    def __init__(self, url: str):
        hostport, _, path = url.removeprefix("http://").partition("/")
        self.host, port = hostport.rsplit(":", 1)
        self.port = int(port)
        self.path = "/" + path
        self.reader = self.writer = None

    async def open(self):
        self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
        sock = self.writer.get_extra_info("socket")
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    async def post(self, body: bytes, response_size: int) -> bytes:
        self.writer.write(
            (
                f"POST {self.path} HTTP/1.1\r\nHost: {self.host}\r\n"
                f"Content-Type: application/octet-stream\r\nContent-Length: {len(body)}\r\n"
                f"x-response-size: {response_size}\r\n\r\n"
            ).encode()
            + body
        )
        head = await self.reader.readuntil(b"\r\n\r\n")
        status = int(head.split(b" ", 2)[1])
        headers = {}
        for line in head.split(b"\r\n")[1:]:
            if line:
                k, _, v = line.partition(b":")
                headers[k.strip().lower()] = v.strip()
        if b"content-length" in headers:
            data = await self.reader.readexactly(int(headers[b"content-length"]))
        else:  # chunked
            parts = []
            while True:
                n = int((await self.reader.readuntil(b"\r\n")).split(b";")[0], 16)
                parts.append(await self.reader.readexactly(n + 2))
                if n == 0:
                    break
                parts[-1] = parts[-1][:-2]
            data = b"".join(parts[:-1])
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {data[:200]!r}")
        return data

    def close(self):
        if self.writer is not None:
            self.writer.close()


async def run_row(name, urls, nlat, ntasks, window, body, response_size):
    """One row: latency with one request at a time, then throughput with ``window`` in
    flight (one connection each). Connections go to ``urls`` round robin."""
    conns = [Conn(urls[i % len(urls)]) for i in range(window)]
    await asyncio.gather(*(c.open() for c in conns))
    try:
        for c in conns:  # warm up every connection
            await c.post(body, response_size)

        lat = []
        for i in range(nlat):
            c = conns[i % len(conns)]
            t0 = time.perf_counter()
            data = await c.post(body, response_size)
            lat.append((time.perf_counter() - t0) * 1e6)
            assert len(data) == response_size, len(data)

        counter = iter(range(ntasks))

        async def client(c):
            for _ in counter:
                await c.post(body, response_size)

        t0 = time.perf_counter()
        await asyncio.gather(*(client(c) for c in conns))
        elapsed = time.perf_counter() - t0
    finally:
        for c in conns:
            c.close()

    lat.sort()
    print(
        f"{name:<8} {len(body):>9} {response_size:>9} {lat[len(lat) // 2]:>9.0f} "
        f"{lat[int(len(lat) * 0.99) - 1]:>9.0f} {statistics.mean(lat):>9.0f} "
        f"{ntasks / elapsed:>12.0f}"
    )


async def bench(args, ckpt_dir):
    transport = transport_registry.get("zmq")["transport"]()
    secret = os.urandom(8).hex()
    server, client = transport.create_child_pipe("bench-parent", secret, "router-pool", secret)
    pool = OnlineVLLMPool(
        name="router-pool",
        conn=client,
        actor_class=EchoServer,
        actor_kwargs={"model": "echo", "cache_dir": "/unused"},
        stage_weights=False,  # echo servers: no weights to copy
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir=ckpt_dir,
        router_host="127.0.0.1",
        autoscale=AutoscaleConfig(
            min_actors=args.actors, max_actors=args.actors, max_inflight_per_actor=args.window
        ),
    )
    cluster_client = ClusterClient(node_id="bench", checkpoint_dir=ckpt_dir)
    cluster_client.start()
    cluster_client.submit(pool.create_task(task_id="router-pool", nnodes=1, ppn=1))
    handle = OnlineVLLMPool.create_handle(
        server, default_actor_id=f"router-pool:{secret}", actor_class=EchoServer
    )
    await handle.open()
    try:
        await asyncio.wait_for(handle.wait_actor_ready(), timeout=120.0)
        router = await handle.get_address()
        # The pool is up once its children are alive; their servers start right after.
        while len((await handle.get_status())["ready"]) < args.actors:
            await asyncio.sleep(0.1)
        children = list((await handle.call_all("get_address")).values())
        print(f"router {router}, children {children}")
        print(f"latency n={args.nlat}, throughput n={args.ntasks} window={args.window}\n")
        print(
            f"{'row':<8} {'req B':>9} {'resp B':>9} {'p50 us':>9} {'p99 us':>9} "
            f"{'mean us':>9} {'req/s':>12}"
        )
        path = "/v1/completions"
        direct = [f"http://{c}{path}" for c in children]
        for size in args.size:
            body = os.urandom(size)
            for response_size in args.response_size or [size]:
                for name, urls in (("direct", direct), ("router", [f"http://{router}{path}"])):
                    await run_row(
                        name, urls, args.nlat, args.ntasks, args.window, body, response_size
                    )
    finally:
        try:
            await asyncio.wait_for(handle.stop(), timeout=60.0)
        finally:
            await handle.close()
            cluster_client.teardown()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--actors", type=int, default=2, help="echo children in the pool")
    ap.add_argument("--nlat", type=int, default=1000, help="samples per latency row")
    ap.add_argument("--ntasks", type=int, default=10000, help="requests per throughput row")
    ap.add_argument("--window", type=int, default=64, help="requests in flight")
    ap.add_argument("--size", type=int, nargs="+", default=[512], help="request body sizes, bytes")
    ap.add_argument(
        "--response-size",
        type=int,
        nargs="+",
        default=None,
        help="response body sizes, bytes (default: same as the request: an echo)",
    )
    args = ap.parse_args()

    mp.set_start_method("spawn", force=True)
    tmp = tempfile.mkdtemp(prefix="bench_router_")
    os.environ.setdefault("EL_LOGDIR", os.path.join(tmp, "logs"))  # keep logs out of cwd
    ckpt_dir = os.path.join(tmp, "ckpt")
    process = start_cluster(ckpt_dir, ncpus=args.actors + 2)
    try:
        asyncio.run(bench(args, ckpt_dir))
    finally:
        process.terminate()
        process.join(timeout=10.0)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
