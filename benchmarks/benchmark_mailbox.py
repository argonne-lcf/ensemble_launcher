"""What the mailbox costs: its Redis operations alone, a task end to end through a bridge
compared with a plain ClusterClient, and the `el` command itself.

Three parts (``--part``, default all):

- ``ops``  the mailbox client against a local ``redis-server`` (started here, append-only
           file on, as `el mailbox start` runs it), no cluster:
           * put           tasks/s for batches of 1 / 100 / 1000
           * take+complete tasks/s a bridge could move, per batch size (take, complete; no
                           cluster in between)
           * round trip    one task: put -> take -> complete -> wait, latency per step
                           (p50 / p99)
           * wake          how long `wait` takes to return after `complete` rang the doorbell
- ``e2e``  a local cluster worker (``--ncpus``, ``--result-flush``: its
           ``result_flush_interval``, default 0) and no-op tasks:
           * latency       one task at a time, ClusterClient (submit + flush + result) vs.
                           mailbox (put + wait, through a bridge thread)
           * throughput    ``--ntasks`` at once, both ways
- ``cli``  wall time of ``el submit -- true`` and ``el run -- true`` against the e2e setup
           (Python start-up included).

    python benchmarks/benchmark_mailbox.py                       # everything
    python benchmarks/benchmark_mailbox.py --part ops --ntasks 20000
    python benchmarks/benchmark_mailbox.py --part e2e --block-s 0.05

Needs ``redis-server`` on PATH and redis-py (the ``mailbox`` extra). Run with the venv
activated (the cluster launches plain ``python``).
"""

import argparse
import multiprocessing as mp
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import numpy as np

from ensemble_launcher.comm.messages import Result, TaskUpdate, encode_result_row
from ensemble_launcher.mailbox import (
    STATE_CODE,
    MailboxBridge,
    ResultChunk,
    TaskState,
    create_mailbox_client,
    create_mailbox_server,
    new_batch_id,
)
from ensemble_launcher.orchestrator import ClusterClient, make_task

# The no-op task: a builtin, so the worker's process pool can pickle it by reference
# (a function defined in this script's __main__ doesn't exist in the pool's processes).
noop = int


# ------------------------------------------------------------------ helpers


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def ms(xs):
    return f"p50 {pct(xs, 50) * 1e3:8.2f} ms   p99 {pct(xs, 99) * 1e3:8.2f} ms"


def fresh_client(url):
    """A client on an empty database (the group is made again by the new client)."""
    c = create_mailbox_client(url)
    c.r.flushdb()
    c.close()
    return create_mailbox_client(url)


def done_results(claim):
    """Every row of a claim done, as one chunk acking its entry."""
    _, payload = encode_result_row(Result(task_id="t", success=True, data=None))
    rows = np.arange(claim.n) if claim.rows is None else np.asarray(claim.rows, dtype=np.int64)
    n = len(rows)
    return [ResultChunk(claim.batch, rows, bytes([STATE_CODE[TaskState.DONE]]) * n, payload * n,
                        np.arange(n + 1, dtype=np.int64) * len(payload), [claim.entry])]  # fmt: skip


def frames_for(n):
    """The frames of a batch of n no-op tasks, each put with fresh uids (as `Task` makes
    them) without building n tasks per put."""
    frames = TaskUpdate.from_tasks([make_task(noop) for _ in range(n)]).to_byte_array()
    frames = [bytes(f) for f in frames]

    def fresh():
        out = list(frames)
        out[2] = os.urandom(16 * n)
        return out

    return fresh


def start_worker(ckpt_dir: str, ncpus: int, result_flush_interval: float) -> mp.Process:
    """A cluster-mode worker named "bench" (as the mailbox tests start one)."""
    from ensemble_launcher.config import LauncherConfig, SystemConfig
    from ensemble_launcher.orchestrator import AsyncWorker
    from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=ncpus, cpus=list(range(1, ncpus + 1)))
    )
    w = AsyncWorker(
        "bench",
        LauncherConfig(
            task_executor_name="async_processpool",
            comm_name="async_zmq",
            report_interval=100.0,
            cluster=True,
            checkpoint_dir=ckpt_dir,
            result_flush_interval=result_flush_interval,
        ),
        JobResource(resources=[sys_info], nodes=[socket.gethostname()]),
    )
    p = mp.Process(target=w.create_an_event_loop)
    p.start()
    return p


# ------------------------------------------------------------------ parts


def bench_ops(url, ntasks, nround):
    print(f"\n== ops: mailbox client alone ({ntasks} tasks per row) ==")

    for batch in (1, 100, 1000):
        fresh = frames_for(batch)
        mb = fresh_client(url)
        t0 = time.perf_counter()
        for _ in range(0, ntasks, batch):
            mb.put(fresh(), new_batch_id())
        dt = time.perf_counter() - t0
        print(f"put            batch {batch:5d}: {ntasks / dt:10.0f} tasks/s")
        mb.close()

    for batch in (1, 100, 1000):
        fresh = frames_for(batch)
        mb = fresh_client(url)
        for _ in range(0, ntasks, batch):
            mb.put(fresh(), new_batch_id())
        moved = 0
        t0 = time.perf_counter()
        while moved < ntasks:
            claim = mb.take("bench", 0.0, 3)
            if claim is None:
                break
            results = done_results(claim)
            mb.complete(results)
            moved += len(results[0].rows)
        dt = time.perf_counter() - t0
        print(f"take+complete  batch {batch:5d}: {moved / dt:10.0f} tasks/s")
        mb.close()

    fresh = frames_for(1)
    mb = fresh_client(url)
    steps = {k: [] for k in ("put", "take", "complete", "wait", "total")}
    for _ in range(nround):
        t0 = time.perf_counter()
        tid = mb.put(fresh(), new_batch_id())
        t1 = time.perf_counter()
        claim = mb.take("bench", 1.0, 3)
        t2 = time.perf_counter()
        mb.complete(done_results(claim))
        t3 = time.perf_counter()
        mb.wait(tid, timeout=5)
        t4 = time.perf_counter()
        for k, a, b in (("put", t0, t1), ("take", t1, t2), ("complete", t2, t3),
                        ("wait", t3, t4), ("total", t0, t4)):  # fmt: skip
            steps[k].append(b - a)
    print(f"round trip, one task ({nround} times):")
    for k, xs in steps.items():
        print(f"  {k:15s} {ms(xs)}")

    wake = []
    for _ in range(nround):
        tid = mb.put(fresh(), new_batch_id())
        claim = mb.take("bench", 1.0, 3)
        returned = threading.Event()
        box = {}

        def waiter(tid=tid, box=box, returned=returned):
            mb.wait(tid, timeout=5)
            box["t"] = time.perf_counter()
            returned.set()

        th = threading.Thread(target=waiter)
        th.start()
        time.sleep(0.005)  # the waiter is blocked in BLPOP by now
        t0 = time.perf_counter()
        mb.complete(done_results(claim))
        returned.wait(5)
        th.join()
        wake.append(box["t"] - t0)
    print(f"wake: complete -> blocked wait returns   {ms(wake)}")
    mb.close()


def bench_e2e(url, ckpt, ntasks, nlat, block_s):
    print(f"\n== e2e: local worker, no-op tasks (bridge block_s={block_s}) ==")

    with ClusterClient(checkpoint_dir=ckpt, node_id="bench") as client:
        client.submit_batch([make_task(noop)]).pop().result(timeout=60)  # warm up
        lat = []
        for _ in range(nlat):
            t0 = time.perf_counter()
            fut = client.submit_batch([make_task(noop)])[0]
            client.flush()
            fut.result(timeout=60)
            lat.append(time.perf_counter() - t0)
        print(f"latency    ClusterClient (submit+flush)  {ms(lat)}")
        t0 = time.perf_counter()
        futs = client.submit_batch([make_task(noop) for _ in range(ntasks)])
        client.flush()
        for f in futs:
            f.result(timeout=300)
        dt = time.perf_counter() - t0
        print(f"throughput ClusterClient, {ntasks} tasks       {ntasks / dt:10.0f} tasks/s")

    mb = fresh_client(url)
    bridge = MailboxBridge(create_mailbox_client(url), ckpt, node_id="bench",
                           consumer="bench-bridge", block_s=block_s)  # fmt: skip
    th = threading.Thread(target=bridge.run, daemon=True)
    th.start()
    assert bridge.started.wait(60), "bridge did not start"
    try:
        mb.wait(mb.put_tasks([make_task(noop)]), timeout=60)  # warm up
        lat = []
        for _ in range(nlat):
            t0 = time.perf_counter()
            mb.wait(mb.put_tasks([make_task(noop)]), timeout=60)
            lat.append(time.perf_counter() - t0)
        print(f"latency    mailbox (put+wait)            {ms(lat)}")
        tasks = [make_task(noop) for _ in range(ntasks)]
        t0 = time.perf_counter()
        batch = mb.put_tasks(tasks)
        info = mb.wait(batch, timeout=600)
        dt = time.perf_counter() - t0
        ok = info.counts.get(TaskState.DONE, 0)
        print(f"throughput mailbox, {ntasks} tasks             {ntasks / dt:10.0f} tasks/s "
              f"({ok} done)")  # fmt: skip
    finally:
        bridge.stop()
        th.join(timeout=30)
        mb.close()


def bench_cli(url, nrep):
    print(f"\n== cli: `el` commands ({nrep} times each, Python start-up included) ==")
    env = {**os.environ, "EL_MAILBOX": url}
    el = [sys.executable, "-m", "ensemble_launcher.cli"]
    with tempfile.TemporaryDirectory() as cwd:
        for name, args in (("el submit -- true", ["submit", "--", "true"]),
                           ("el run -- true", ["run", "--", "true"])):  # fmt: skip
            xs = []
            for _ in range(nrep):
                t0 = time.perf_counter()
                r = subprocess.run(el + args, env=env, cwd=cwd, capture_output=True)
                xs.append(time.perf_counter() - t0)
                if r.returncode != 0:
                    print(f"  {name} failed: {r.stderr.decode()[-300:]}")
            print(f"{name:20s} {ms(xs)}")
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-c", "import ensemble_launcher.cli"], env=env)
        print(f"{'(import cli only)':20s} {(time.perf_counter() - t0) * 1e3:8.2f} ms")


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=["all", "ops", "e2e", "cli"], default="all")
    ap.add_argument("--ntasks", type=int, default=10000, help="tasks per throughput row")
    ap.add_argument("--nround", type=int, default=200, help="samples per ops latency row")
    ap.add_argument("--nlat", type=int, default=30, help="samples per e2e latency row")
    ap.add_argument("--ncpus", type=int, default=4, help="cores of the e2e worker")
    ap.add_argument("--block-s", type=float, default=1.0, help="the bridge's take block")
    ap.add_argument(
        "--result-flush",
        type=float,
        default=0.0,
        help="the worker's result_flush_interval (0: each result sent at once)",
    )
    ap.add_argument("--nrep", type=int, default=5, help="runs per cli row")
    a = ap.parse_args()
    if shutil.which("redis-server") is None:
        sys.exit("redis-server not found on PATH")

    tmp = tempfile.mkdtemp(prefix="el_mb_bench_")
    server = create_mailbox_server("redis", os.path.join(tmp, "mailbox"))
    url = server.start(bind="127.0.0.1").url
    worker = None
    try:
        if a.part in ("all", "ops"):
            bench_ops(url, a.ntasks, a.nround)
        if a.part in ("all", "e2e", "cli"):
            ckpt = os.path.join(tmp, f"ckpt_{uuid.uuid4().hex[:8]}")
            worker = start_worker(ckpt, a.ncpus, a.result_flush)
            if a.part in ("all", "e2e"):
                bench_e2e(url, ckpt, min(a.ntasks, 2000), a.nlat, a.block_s)
            if a.part in ("all", "cli"):
                bridge = MailboxBridge(create_mailbox_client(url), ckpt, node_id="bench",
                                       consumer="cli-bridge", block_s=a.block_s)  # fmt: skip
                th = threading.Thread(target=bridge.run, daemon=True)
                th.start()
                bridge.started.wait(60)
                try:
                    bench_cli(url, a.nrep)
                finally:
                    bridge.stop()
                    th.join(timeout=30)
    finally:
        if worker is not None:
            worker.terminate()
            worker.join(timeout=10)
        server.stop()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
