"""What putting tasks in the mailbox and taking them out costs, for 1 / 1 000 / 1 000 000
tasks. No cluster: only the producer side (what `el submit-batch` does) and the bridge side
up to the frames it would send.

Phases, per size N (each timed on its own):

- ``build``   make N `Task`s (the same for every mailbox version; not part of put)
- ``encode``  turn them into what the mailbox stores
- ``put``     one `put` call, as `el submit-batch` makes, until it returns (durable)
- ``take``    everything the bridge does until all N tasks are ready to go out as
              `TaskUpdate` frames (no send)

Columns: wall time (ms) and tasks/s per phase, Redis ``used_memory`` growth after the put,
and the bytes per task of the frames that would be sent. Each phase is printed as soon
as it finishes, so a size that runs out of time or memory still shows what completed.

The server is the mailbox's (`create_mailbox_server`: password, append-only file on), in
a temp dir; the database is flushed before each size.

    python benchmarks/benchmark_mailbox_put_take.py
    python benchmarks/benchmark_mailbox_put_take.py --sizes 1,1000 --repeat 5
    python benchmarks/benchmark_mailbox_put_take.py --kind call

It runs against either mailbox: the one storing TaskUpdate frames per batch, or the older
one storing one record per task (detected by its API). To time an old checkout, put it
first on ``PYTHONPATH`` and run from outside the repo.

Needs ``redis-server`` on PATH and redis-py (the ``mailbox`` extra).
"""

import argparse
import math
import os
import resource
import shutil
import statistics
import sys
import tempfile
import time

import ensemble_launcher.mailbox as mailbox
from ensemble_launcher.comm.messages import TaskUpdate
from ensemble_launcher.ensemble import Task
from ensemble_launcher.mailbox import create_mailbox_client, create_mailbox_server

CONSUMER = "bench-bridge"
TAKE_BATCH = 1000  # the old bridge's default `batch`
MAX_ATTEMPTS = 3
# The mailbox before TaskUpdate frames were stored (one record per task): to time a checkout
# of that code, put it first on PYTHONPATH and run from outside the repo.
OLD_API = hasattr(mailbox, "new_task_id")


def make_tasks(n: int, kind: str, out_dir: str):
    """N tasks shaped like the ones `el submit-batch` makes."""
    if kind == "call":
        return [Task(task_id=f"b-{i}", nnodes=1, ppn=1, executable=math.sqrt, args=(i,),
                     run_dir=out_dir, serialize_executable_by_value=False)
                for i in range(n)]  # fmt: skip
    return [Task(task_id=f"b-{i}", nnodes=1, ppn=1, executable="echo", args=(str(i),),
                 run_dir=out_dir, stdout_file=os.path.join(out_dir, f"{i}.out"),
                 stderr_file=os.path.join(out_dir, f"{i}.err"))
            for i in range(n)]  # fmt: skip


# ------------------------------------------------------------------ mailbox version under test


def encode(tasks):
    if OLD_API:
        from ensemble_launcher.ensemble.ensemble import encode_task

        return [encode_task(t) for t in tasks]
    return TaskUpdate.from_tasks(tasks).to_byte_array()


def put(mb, encoded) -> None:
    if OLD_API:
        mb.put(encoded, batch=mailbox.new_task_id())
    else:
        mb.put(encoded, mailbox.new_batch_id())


def take(mb, n: int) -> int:
    """Take all n tasks as the bridge does, up to the frames it would send; their bytes.

    Old: take, mark_submitted, decode each task (fresh uid), then what `ClusterClient` did
    with them: one TaskUpdate per take, encoded. New: take entries; their frames go out as
    stored (with a fresh uids frame), or `select`ed for a subset."""
    import os
    import uuid

    got = nbytes = 0
    while got < n:
        if OLD_API:
            from ensemble_launcher.ensemble.ensemble import decode_task

            claims = mb.take(CONSUMER, TAKE_BATCH, 0.0)
            if not claims:
                raise RuntimeError(f"queue empty after {got} of {n} tasks")
            ok = mb.mark_submitted(claims)
            tasks = [decode_task(uuid.uuid4().bytes, c.meta, c.deep)
                     for c, go in zip(claims, ok) if go]  # fmt: skip
            frames = TaskUpdate.from_tasks(tasks).to_byte_array()
            got += len(claims)
        else:
            claim = mb.take(CONSUMER, 0.0, MAX_ATTEMPTS)
            if claim is None:
                raise RuntimeError(f"queue empty after {got} of {n} tasks")
            frames = list(claim.frames_to_send())
            k = claim.n if claim.rows is None else len(claim.rows)
            frames[2] = os.urandom(16 * k)  # what the bridge does: fresh uids per send
            got += k
        nbytes += sum(len(f) for f in frames)
    return nbytes


# ------------------------------------------------------------------ driver


def used_memory(mb) -> int:
    return int(mb.r.info("memory")["used_memory"])


def ms(s):
    return f"{s * 1e3:11,.2f} ms"


def fmt_rate(n, s):
    return f"{n / s:12,.0f}/s" if s > 0 else f"{'-':>14}"


def run_size(url, n, kind, out_dir, repeat):
    rows = {"build": [], "encode": [], "put": [], "take": []}
    mem = wire = 0
    for r in range(repeat):
        mb = create_mailbox_client(url)
        mb.r.flushdb()
        mb.close()
        mb = create_mailbox_client(url)  # makes the consumer group again
        mem0 = used_memory(mb)

        t0 = time.perf_counter()
        tasks = make_tasks(n, kind, out_dir)
        rows["build"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        encoded = encode(tasks)
        rows["encode"].append(time.perf_counter() - t0)
        del tasks

        t0 = time.perf_counter()
        put(mb, encoded)
        rows["put"].append(time.perf_counter() - t0)
        del encoded
        mem = used_memory(mb) - mem0
        if repeat == 1:
            print(f"  {n:>9,}  put done: {rows['put'][-1]:.3f} s, redis +{mem / 2**20:.1f} MB",
                  flush=True)  # fmt: skip

        t0 = time.perf_counter()
        nbytes = take(mb, n)
        rows["take"].append(time.perf_counter() - t0)
        wire = nbytes / n
        mb.close()
        if repeat > 1:
            print(f"  {n:>9,}  run {r + 1}/{repeat} done", flush=True)

    med = {k: statistics.median(v) for k, v in rows.items()}
    print(
        f"{n:>11,} | build {ms(med['build'])} | encode {ms(med['encode'])} "
        f"| put {ms(med['put'])} {fmt_rate(n, med['put'])} "
        f"| take {ms(med['take'])} {fmt_rate(n, med['take'])} "
        f"| redis +{mem / 2**20:9.1f} MB | wire {wire:7.0f} B/task",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", default="1,1000,1000000", help="comma-separated task counts")
    ap.add_argument("--repeat", type=int, default=None,
                    help="runs per size, median reported (default 3 up to 1000 tasks, else 1)")  # fmt: skip
    ap.add_argument("--kind", choices=["shell", "call"], default="shell",
                    help="shell: commands with output files; call: a function by reference")  # fmt: skip
    a = ap.parse_args()
    if shutil.which("redis-server") is None:
        sys.exit("redis-server not found on PATH")

    tmp = tempfile.mkdtemp(prefix="el_mb_put_take_")
    server = create_mailbox_server("redis", os.path.join(tmp, "mailbox"))
    url = server.start(bind="127.0.0.1").url
    out_dir = os.path.join(tmp, "out")
    import ensemble_launcher

    code = os.path.dirname(os.path.dirname(os.path.abspath(ensemble_launcher.__file__)))
    print(f"== mailbox put / take, {a.kind} tasks, {'old' if OLD_API else 'new'} mailbox "
          f"from {code} ==", flush=True)  # fmt: skip
    try:
        for n in (int(s) for s in a.sizes.split(",")):
            run_size(url, n, a.kind, out_dir, a.repeat or (3 if n <= 1000 else 1))
    finally:
        server.stop()
        shutil.rmtree(tmp, ignore_errors=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KB on Linux
    print(f"peak RSS of this process: {rss_mb:,.0f} MB")


if __name__ == "__main__":
    main()
