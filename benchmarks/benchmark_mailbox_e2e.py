"""The submit path, timed end to end: put a batch in the mailbox (Redis) -> ``el bridge``
(its own process) -> a cluster node. Tasks are never run.

The node is a sink: a cluster-mode worker whose client ``TaskUpdate`` handler only counts the
rows it received (``INCRBY`` on a key in the mailbox's Redis) and drops them -- nothing is
scheduled, run, or sent back.

The tasks are built first, untimed, as ``el submit-batch`` builds them (its own
``_batch_tasks``: ensemble expansion and one ``Task`` each). Per batch size N, from just
before the put:

- ``put``        the put returns: encoded (``encode_task`` per task on the old code, one
                 ``TaskUpdate`` on the new) and written; the batch is durable in the mailbox
- ``submitted``  no task of the batch is left waiting in the mailbox (new / held / queued /
                 claimed): the bridge has taken all of them. Both versions mark this before
                 sending, so it is *not* delivery
- ``received``   the node has decoded all N tasks (the sink's counter reaches N)

The tasks are what ``el submit-batch --call builtins:int -p i=linspace(0,N-1,N) -- {i}``
makes. Polling every ``--poll-ms`` gives ``submitted`` / ``received``.

It works with either mailbox version (old: `encode_task` + `put`), so it times the code it is
run with. To time another checkout, put it first on ``PYTHONPATH`` and run from a directory
outside the repo (see ``--help``); the worker and the bridge are started as child processes
and inherit it. The old code's bridge needs ``--bridge-args "--max-inflight 2000000"``.

    python benchmarks/benchmark_mailbox_e2e.py
    python benchmarks/benchmark_mailbox_e2e.py --sizes 1,1000,100000,1000000 --repeat 1

Needs ``redis-server`` on PATH and redis-py (the ``mailbox`` extra).
"""

import argparse
import multiprocessing as mp
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

import ensemble_launcher
from ensemble_launcher.mailbox import TaskState, create_mailbox_client, create_mailbox_server

_WAITING = ("new", "held", "queued", "claimed")  # not taken yet (any version)
_RECV_KEY = "bench:received"  # the sink's row counter, in the mailbox's Redis


def _sink_class():
    from ensemble_launcher.orchestrator import AsyncWorker

    class SinkWorker(AsyncWorker):
        """Counts the task rows clients send and drops them: nothing runs."""

        def __init__(self, *args, redis_url: str, **kwargs):
            super().__init__(*args, **kwargs)
            self._bench_redis_url = redis_url
            self._bench_redis = None

        def _update_tasks(self, taskupdate, client_id=None):
            if client_id is None:  # from the parent (none in cluster mode): keep it
                return super()._update_tasks(taskupdate, client_id)
            if self._bench_redis is None:
                import redis

                self._bench_redis = redis.Redis.from_url(self._bench_redis_url)
            self._bench_redis.incrby(_RECV_KEY, taskupdate.ntasks)
            return {}, {}

    return SinkWorker


def _run_sink(*args, **kwargs):
    """Spawn target: build the sink in the child (a class made in a function can't be pickled)."""
    _sink_class()(*args, **kwargs).create_an_event_loop()


def start_worker(ckpt_dir: str, ncpus: int, redis_url: str) -> mp.Process:
    """A cluster-mode sink worker named "bench"."""
    from ensemble_launcher.config import LauncherConfig, SystemConfig
    from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=ncpus, cpus=list(range(1, ncpus + 1)))
    )
    config = LauncherConfig(
        task_executor_name="async_processpool",
        comm_name="async_zmq",
        report_interval=100.0,
        cluster=True,
        checkpoint_dir=ckpt_dir,
    )
    resources = JobResource(resources=[sys_info], nodes=[socket.gethostname()])
    p = mp.Process(target=_run_sink, args=("bench", config, resources),
                   kwargs={"redis_url": redis_url})  # fmt: skip
    p.start()
    return p


def el_cmd(*args) -> list:
    return [sys.executable, "-m", "ensemble_launcher.cli", *args]


def build_batch(n: int):
    """(batch id, put function) for N tasks, built as ``el submit-batch`` builds them; the
    put function encodes and writes them (either mailbox version)."""
    from ensemble_launcher import cli, mailbox

    old = hasattr(mailbox, "new_task_id")  # the code before the TaskUpdate mailbox
    batch = mailbox.new_task_id() if old else mailbox.new_batch_id()
    params = cli._parse_params([f"i=linspace(0,{max(n - 1, 0)},{n})"])
    tasks = cli._batch_tasks(batch, cli._load_callable("builtins:int"), ["{i}"], params,
                             "many-to-many", 1, 1, 0, {}, None, None, None, None, None, None)  # fmt: skip
    if old:
        from ensemble_launcher.ensemble.ensemble import encode_task

        return batch, lambda mb: mb.put([encode_task(t) for t in tasks], batch=batch)
    return batch, lambda mb: mb.put_tasks(tasks, batch=batch)


def counts(info) -> dict:
    return {s.value: c for s, c in info.counts.items()}


def run_once(url: str, n: int, poll_s: float, timeout: float) -> dict:
    import redis

    r = redis.Redis.from_url(url)
    r.set(_RECV_KEY, 0)
    mb = create_mailbox_client(url)
    batch, put = build_batch(n)  # untimed
    t0 = time.perf_counter()
    put(mb)
    t_put = time.perf_counter() - t0
    t_sub = t_recv = None
    while t_sub is None or t_recv is None:
        now = time.perf_counter() - t0
        if t_sub is None:
            info = mb.batch_status(batch)
            c = counts(info)
            if sum(c.get(s, 0) for s in _WAITING) == 0:
                t_sub = now
            elif c.get(TaskState.FAILED.value, 0) or c.get(TaskState.LOST.value, 0):
                raise RuntimeError(f"N={n}: {info.summary()}")
        if t_recv is None and int(r.get(_RECV_KEY) or 0) >= n:
            t_recv = now
        if now > timeout:
            raise TimeoutError(
                f"N={n}: not received after {timeout}s: {mb.batch_status(batch).summary()}"
            )
        time.sleep(poll_s)
    mb.close()
    r.close()
    return {"put": t_put, "submitted": t_sub, "received": t_recv}


def fmt_s(s: float) -> str:
    return f"{s * 1e3:11,.1f} ms" if s < 10 else f"{s:11,.2f} s "


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", default="1,1000,100000", help="comma-separated batch sizes")
    ap.add_argument("--repeat", type=int, default=None,
                    help="runs per size, median reported (default 5 up to 1000 tasks, else 1)")  # fmt: skip
    ap.add_argument("--ncpus", type=int, default=8, help="cores of the worker")
    ap.add_argument("--poll-ms", type=float, default=2.0, help="batch status poll period")
    ap.add_argument("--timeout", type=float, default=3600.0, help="per run, seconds")
    ap.add_argument("--label", default=None, help="name printed with the results")
    ap.add_argument("--bridge-args", default="",
                    help="extra ``el bridge`` options, e.g. the old bridge's "
                         "'--max-inflight 2000000' (it stops taking at 10000 unfinished "
                         "tasks, and the sink never finishes any)")  # fmt: skip
    a = ap.parse_args()
    if shutil.which("redis-server") is None:
        sys.exit("redis-server not found on PATH")

    code = os.path.dirname(os.path.dirname(os.path.abspath(ensemble_launcher.__file__)))
    print(f"== mailbox end to end: {a.label + ', ' if a.label else ''}code from {code} ==",
          flush=True)  # fmt: skip
    tmp = tempfile.mkdtemp(prefix="el_mb_e2e_")
    server = create_mailbox_server("redis", os.path.join(tmp, "mailbox"))
    url = server.start(bind="127.0.0.1").url
    ckpt = os.path.join(tmp, f"ckpt_{uuid.uuid4().hex[:8]}")
    worker = start_worker(ckpt, a.ncpus, url)
    log = open(os.path.join(tmp, "bridge.log"), "w")
    bridge = subprocess.Popen(
        el_cmd("bridge", "--mailbox", url, "--checkpoint-dir", ckpt, "--node", "bench",
               "--consumer", "bench-bridge", *a.bridge_args.split()),
        cwd=tmp, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    try:
        run_once(url, 1, a.poll_ms / 1e3, 120.0)  # warm-up: bridge and worker are up
        for n in (int(s) for s in a.sizes.split(",")):
            reps = a.repeat or (5 if n <= 1000 else 1)
            runs = [run_once(url, n, a.poll_ms / 1e3, a.timeout) for _ in range(reps)]
            med = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
            print(f"{n:>10,} | put {fmt_s(med['put'])} | submitted {fmt_s(med['submitted'])} "
                  f"| received {fmt_s(med['received'])} {n / med['received']:10,.0f} tasks/s "
                  f"| received - put {fmt_s(med['received'] - med['put'])} "
                  f"| ({reps} run{'s' if reps > 1 else ''})", flush=True)  # fmt: skip
    finally:
        bridge.terminate()
        try:
            bridge.wait(timeout=30)
        except subprocess.TimeoutExpired:
            bridge.kill()
        log.close()
        worker.terminate()
        worker.join(timeout=10)
        server.stop()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
