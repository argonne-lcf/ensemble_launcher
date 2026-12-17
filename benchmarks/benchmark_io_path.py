"""Cost of the path between a node (the connection's front end) and its IOProcess, with no
socket: only our code, asyncio and (out of process) the Unix-socket ``SocketIOQueue``.

The connection is a real ``AsyncZMQRouterConnection`` front end (``req_res``) whose IOProcess
is ``LoopbackIO``: the real ``IOProcess`` loops (``_send_loop`` / ``_send`` / ``_recv_loop``:
sender check, ACK, dedup, route) over an in-memory transport. For every data send the "peer"
ACKs it at once and echoes it back as a new incoming message. One round:

  send:  app ``await conn.send()`` -> IOProcess -> raw send -> ACK in -> ``send()`` returns
  echo:  the echo reaches ``_raw_recv`` -> IOProcess (check, ACK, dedup) -> app ``recv()``

``--io-process`` runs the IOProcess in its own process (``comm_io_process``), else on the
caller's loop. Both processes stamp every stage on one clock (the child writes its stamps to a
file when it closes), so the timeline covers the whole path; ``--no-stages`` times whole
rounds only. The asyncio building blocks the path uses are timed alone, as the floor.

    python benchmarks/benchmark_io_path.py --n 5000 [--io-process]
"""

import argparse
import asyncio
import json
import os
import statistics
import tempfile
import time

from ensemble_launcher.comm.pipe import AsyncZMQRouterConnection
from ensemble_launcher.comm.pipe import io_process as iop

PEER, PEER_SECRET = "peer", "ps"
PEER_FRAME = f"{PEER}:{PEER_SECRET}".encode()
_STAMP_FILE = "EL_BENCH_IO_STAMPS"  # set: stamp, and the IOProcess writes its stamps here

T = []  # (label, ns) in this process


def rec(label):
    if STAMP:
        T.append((label, time.perf_counter_ns()))


class LoopbackIO(iop.IOProcess):
    """IOProcess over an in-memory transport: the peer ACKs every data send at once and
    echoes it back as a new message."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inbox = None  # made on the IOProcess's own loop

    @property
    def address(self):
        return "loopback"

    async def _raw_open(self):
        self.inbox = asyncio.Queue()

    async def _raw_close(self):
        path = os.environ.get(_STAMP_FILE)
        if path and os.getpid() != _OWNER_PID:  # out of process: hand our stamps over
            with open(path, "w") as f:
                json.dump(T, f)

    def _raw_send(self, data, msg_id=None, target_id=None):
        fut = (
            asyncio.get_running_loop().create_future()
        )  # done at once, like a pyzmq send that fits
        fut.set_result(self._loopback(data, msg_id))
        return fut

    def _loopback(self, data, msg_id):
        if data == iop._ACK:
            rec("io: ACK for the echo sent")
            return True
        rec("io: data raw send (peer ACKs and echoes)")
        self.inbox.put_nowait([PEER_FRAME, msg_id, iop._ACK])
        self.inbox.put_nowait([PEER_FRAME, os.urandom(16), *data])
        return True

    async def _raw_recv(self):
        frames = await self.inbox.get()
        rec(f"io: _raw_recv returned {'ACK' if frames[-1] == iop._ACK else 'echo'}")
        return frames


class LoopbackConnection(AsyncZMQRouterConnection):
    def _make_io(self):
        return LoopbackIO(
            self._identity,
            self._secret_id,
            req_res=self._req_res,
            expected_remotes=self._expected_remotes,
            sender_rule=self._unknown_sender_validator,
        )


def instrument():
    def wrap(cls, name, label, is_async):
        f = getattr(cls, name)
        if is_async:

            async def g(*a, **k):
                r = await f(*a, **k)
                rec(label)
                return r
        else:

            def g(*a, **k):
                rec(label)
                return f(*a, **k)

        setattr(cls, name, g)

    wrap(iop.IOProcess, "_start_send", "io: send item taken off the queue", False)
    wrap(iop.IOProcess, "_raw_send_over", "io: raw send over", False)


# Module level, so a spawned IOProcess (which imports this module) stamps too.
_OWNER_PID = int(os.environ.get("EL_BENCH_OWNER_PID", "0"))
STAMP = bool(os.environ.get(_STAMP_FILE))
if STAMP:
    instrument()


def stats(xs):
    xs = sorted(x / 1e3 for x in xs)
    return statistics.median(xs), xs[int(0.9 * len(xs))], statistics.fmean(xs)


def timeline(rounds, stamps):
    """Median time of each stage since its round's start; a stage belongs to the round whose
    [start, end] holds it (first occurrence per round)."""
    stamps = sorted(stamps, key=lambda x: x[1])
    rows, i = {}, 0
    for t0, t1 in rounds:
        while i < len(stamps) and stamps[i][1] < t0:
            i += 1
        seen = set()
        j = i
        while j < len(stamps) and stamps[j][1] <= t1:
            label, t = stamps[j]
            if label not in seen:
                seen.add(label)
                rows.setdefault(label, []).append((t - t0) / 1e3)
            j += 1
    out = sorted((statistics.median(v), k) for k, v in rows.items() if len(v) >= len(rounds) // 2)
    prev = 0.0
    for t, label in out:
        print(f"    {t:7.1f}  +{t - prev:6.1f}   {label}")
        prev = t


async def floor(n):
    """The asyncio pieces the path is built from, alone."""
    q1, q2 = asyncio.Queue(), asyncio.Queue()

    async def echo():
        while True:
            q2.put_nowait(await q1.get())

    task = asyncio.create_task(echo())
    await asyncio.sleep(0)
    out = {}

    def timed(label, lat):
        out[label] = lat

    lat = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        q1.put_nowait(1)
        await q2.get()
        lat.append(time.perf_counter_ns() - t0)
    timed("queue -> task -> queue (2 hops)", lat)
    task.cancel()

    async def nothing():
        return 1

    lat = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        await asyncio.create_task(nothing())
        lat.append(time.perf_counter_ns() - t0)
    timed("create_task + await it", lat)

    lat = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        await asyncio.sleep(0)
        lat.append(time.perf_counter_ns() - t0)
    timed("one loop iteration (sleep(0))", lat)
    return out


async def bench(n, warm, io_process):
    conn = LoopbackConnection(
        identity="node", secret_id="ns", address="loopback",
        expected_remotes={PEER: PEER_SECRET}, req_res=True, io_process=io_process,
    )  # fmt: skip
    await conn.open()
    payload = [b"x" * 64]
    target = PEER_FRAME.decode()
    send_lat, rtt, rounds = [], [], []
    for i in range(warm + n):
        t0 = time.perf_counter_ns()
        rec("app: send() called")
        assert await conn.send(payload, target_id=target, timeout=5.0)
        t1 = time.perf_counter_ns()
        rec("app: send() returned")
        await asyncio.wait_for(conn.recv(), 5.0)
        t2 = time.perf_counter_ns()
        rec("app: recv() returned the echo")
        if i >= warm:
            send_lat.append(t1 - t0)
            rtt.append(t2 - t0)
            rounds.append((t0, t2))
    await conn.close()
    return send_lat, rtt, rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--io-process", action="store_true", help="IOProcess in its own process")
    ap.add_argument("--no-stages", action="store_true", help="time whole rounds only")
    a = ap.parse_args()
    from ensemble_launcher.loop import run

    stamp_file = None
    if not a.no_stages:
        stamp_file = tempfile.mktemp(suffix=".json")
        os.environ[_STAMP_FILE] = stamp_file  # spawned children inherit it
        os.environ["EL_BENCH_OWNER_PID"] = str(os.getpid())
        global STAMP, _OWNER_PID
        STAMP, _OWNER_PID = True, os.getpid()
        instrument()

    fl = run(floor(a.n))
    T.clear()
    send_lat, rtt, rounds = run(bench(a.n, a.warm, a.io_process))
    stamps = list(T)
    if stamp_file and os.path.exists(stamp_file):
        with open(stamp_file) as f:
            stamps += [tuple(x) for x in json.load(f)]
        os.unlink(stamp_file)

    where = "own process (SocketIOQueue)" if a.io_process else "caller's loop (LocalIOQueue)"
    print(f"{a.n} rounds, 64 B, IOProcess on the {where}, stages {'off' if a.no_stages else 'on'}")
    print(f"\n{'':44}{'p50':>8}{'p90':>8}{'mean':>8}   (us)")
    print("asyncio building blocks:")
    for k, v in fl.items():
        print(f"  {k:<42}" + "".join(f"{x:8.1f}" for x in stats(v)))
    print("our path:")
    for k, v in (("send() until ACKed", send_lat), ("send() + recv() of the echo", rtt)):
        print(f"  {k:<42}" + "".join(f"{x:8.1f}" for x in stats(v)))
    if not a.no_stages:
        print("\nmedian time since send() was called (us), and step from the previous row:")
        timeline(rounds, stamps)


if __name__ == "__main__":
    main()
