"""Message round trips between a master and a child, through real AsyncComms.

The master and the child run in two processes, each with its own AsyncComm over ZMQ,
wired the way nodes wire them: the parent's ``create_child_pipe``, and the child given the
client ends. For each pair of message types, the master sends the first message and the
child answers with the second. Then, for each batch size in ``--rows``, two one-way bursts
keeping a window of sends in flight, as a Sender does: the master sends TaskUpdates of that
many tasks, then the child sends IResultBatches of that many rows.

The round-trip table also shows ``send->ACK``: how long the master's ``send()`` alone takes
(with req_res it returns once the child's IOProcess ACKed), which is what a Sender waits per
message before its slot frees.

The bursts call comm directly; the last section drives the real `Sender`, as nodes do: for
each batch size in ``--sender-rows`` and each window in ``--windows`` (the default,
``max_inflight_sends``, is 1). Both merge (``merge=True``): one item arrives per loop
iteration, so items queue up while a send waits for its ACK and leave together, and the table
shows the rows per message that formed.

- tasks, master -> child: queued items joined with ``TaskUpdate.concat`` (a master joins the
  handle arrays and builds one update, `AsyncMaster._build_task_update`);
- results, child -> master: joined with ``IResultBatch.concat`` (``_merge_results``).

    python benchmarks/benchmark_messages.py                  # req_res, in process
    python benchmarks/benchmark_messages.py --io-process     # comm_io_process
    python benchmarks/benchmark_messages.py --no-req-res

Each side decodes what it takes off its comm queue the way a node's consumer does, and both
run on uvloop (`ensemble_launcher.loop.run`), like the nodes.
"""

import argparse
import asyncio
import copy
import logging
import multiprocessing as mp
import socket
import statistics
import time

from ensemble_launcher.comm import AsyncComm, NodeInfo
from ensemble_launcher.comm.messages import (
    Done,
    IResultBatch,
    Message,
    NodeUpdate,
    Result,
    Status,
    Stop,
    TaskRequest,
    TaskUpdate,
)
from ensemble_launcher.config import SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.loop import run  # uvloop if installed, like the nodes
from ensemble_launcher.orchestrator.sender import Outgoing, Sender
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger("benchmark_messages")

WARMUP = 200
WINDOW = 8  # in-flight sends during the burst


def _tasks(n):
    return TaskUpdate.from_tasks(
        [Task(task_id=f"t{i}", nnodes=1, ppn=1, executable="echo", args=(i,)) for i in range(n)]
    )


def _results(n):
    return IResultBatch.from_results(
        [Result(uid=i.to_bytes(16, "big"), task_id=f"t{i}", data=i) for i in range(n)]
    )


def _pairs():
    """name -> (master's message, child's answer), built once and copied per send."""
    nodes = JobResource(
        resources=[NodeResourceList.from_config(SystemConfig(name="local", ncpus=64))],
        nodes=[socket.gethostname()],
    )
    return {
        "small tasks": (_tasks(1), _results(1)),
        "large tasks": (_tasks(1000), _results(1000)),
        "control": (NodeUpdate(nodes=nodes), Status(nrunning_tasks=3, nfree_cores=61, tag="x")),
        "stop": (Stop(), Done(nresults=1000)),
        "work stealing": (_tasks(10), TaskRequest(ntasks=10)),
    }


def _fresh(msg: Message) -> Message:
    """A new message object with the same content (so it gets its own message_id)."""
    out = copy.copy(msg)
    out.message_id = None
    return out


def _decode(item) -> Message:
    """A comm queue item, ``("data", [sender identity, *frames])``, -> its message."""
    return Message.from_byte_array(item[1][1:])


def _nmsgs(args, rows: int) -> int:
    """Messages per burst: ``--burst`` rows' worth, at least 20 messages and at most 2000."""
    return max(20, min(2000, args.burst // rows))


async def _burst(send, msg: Message, nmsgs: int) -> None:
    """Send ``nmsgs`` copies of ``msg``, ``WINDOW`` sends in flight."""
    window = asyncio.Semaphore(WINDOW)

    async def send_one():
        async with window:
            await send(_fresh(msg))

    await asyncio.gather(*(send_one() for _ in range(nmsgs)))


def _nbytes(msg: Message) -> int:
    return sum(len(memoryview(f).cast("B")) for f in msg.to_byte_array())


def _sender_runs(args):
    """(rows, window, items) for each Sender run, in the order both sides go through them."""
    return [(r, w, _nmsgs(args, r)) for r in args.sender_rows for w in args.windows]


def _merge_tasks(items) -> Outgoing:
    """What a master's task build sends: everything queued as one TaskUpdate."""
    if len(items) == 1:
        return Outgoing(_fresh(items[0]))
    return Outgoing(TaskUpdate.concat(items))


def _task_sender(send, window: int, on_delivered) -> Sender:
    return Sender(
        "child", send=send, build=_merge_tasks, merge=True, window=window,
        on_delivered=on_delivered, logger=logger,
    )  # fmt: skip


def _merge_results(items) -> Outgoing:
    """A master's result build (`AsyncMaster._merge_results`)."""
    if len(items) == 1:
        return Outgoing(_fresh(items[0]))
    return Outgoing(IResultBatch.concat(items))


def _result_sender(send, window: int) -> Sender:
    return Sender(
        "parent", send=send, build=_merge_results, merge=True, window=window, logger=logger
    )


# --------------------------------------------------------------------------- #
#  Child                                                                       #
# --------------------------------------------------------------------------- #


async def _child(args, data_conn, hb_conn):
    comm = AsyncComm(
        logger, NodeInfo(node_id="child", secret_id="child_secret", parent_id="parent",
                         parent_secret_id="parent_secret"),
        parent_conn=data_conn, hb_parent_conn=hb_conn, req_res=args.req_res,
        io_process=args.io_process,
    )  # fmt: skip
    await comm.start_monitors()
    await comm.sync_heartbeat_with_parent(timeout=30.0)
    for _, reply in _pairs().values():
        for _ in range(WARMUP + args.n):
            _decode(await comm.from_parent.get())
            await comm.send_message_to_parent(_fresh(reply))

    for rows in args.rows:
        nmsgs = _nmsgs(args, rows)
        ntasks = 0
        for _ in range(nmsgs):  # the master's task burst
            ntasks += _decode(await comm.from_parent.get()).ntasks
        await comm.send_message_to_parent(Done(nresults=ntasks))  # all tasks in
        _decode(await comm.from_parent.get())  # go
        await _burst(comm.send_message_to_parent, _results(rows), nmsgs)

    for rows, window, nitems in _sender_runs(args):
        ntasks = 0
        while ntasks < nitems * rows:  # the master's task Sender
            ntasks += _decode(await comm.from_parent.get()).ntasks
        await comm.send_message_to_parent(Done(nresults=ntasks))  # all tasks in
        _decode(await comm.from_parent.get())  # go
        sender = _result_sender(comm.send_message_to_parent, window)
        sender.start()
        item = _results(rows)
        for _ in range(nitems):  # results finish one per loop iteration
            sender.outbox.put_nowait(item)
            await asyncio.sleep(0)
        await asyncio.wait_for(sender.outbox.join(), 120)
        await sender.close()
    _decode(await comm.from_parent.get())  # the final Stop
    await comm.close()


def child_main(args, data_conn, hb_conn):
    run(_child(args, data_conn, hb_conn))


# --------------------------------------------------------------------------- #
#  Master                                                                      #
# --------------------------------------------------------------------------- #


async def main(args):
    comm = AsyncComm(
        logger, NodeInfo(node_id="parent", secret_id="parent_secret", children_ids=["child"],
                         children_secret_ids={"child": "child_secret"}),
        req_res=args.req_res, io_process=args.io_process,
    )  # fmt: skip
    data_conn, hb_conn = await comm.create_child_pipe(
        child_id="child", child_secret_id="child_secret"
    )
    await comm.start_monitors()
    proc = mp.get_context("spawn").Process(target=child_main, args=(args, data_conn, hb_conn))
    proc.start()
    try:
        if not await comm.sync_heartbeat_with_child(child_id="child", timeout=60.0):
            raise RuntimeError("child never came up")
        print(f"req_res={args.req_res} io_process={args.io_process} n={args.n}")
        print(
            f"  {'pair':<14} {'down':<12} {'up':<12} {'bytes':>9} {'median':>9} {'p90':>9}"
            f" {'mean':>9} {'send->ACK':>10}"
        )
        for name, (down, up) in _pairs().items():
            rtts, acks = [], []
            for i in range(WARMUP + args.n):
                tic = time.perf_counter()
                await comm.send_message_to_child("child", _fresh(down))
                acked = time.perf_counter()
                _decode(await comm.from_children.get())
                if i >= WARMUP:
                    rtts.append(time.perf_counter() - tic)
                    acks.append(acked - tic)
            rtts.sort()
            print(
                f"  {name:<14} {type(down).__name__:<12} {type(up).__name__:<12} "
                f"{_nbytes(down) + _nbytes(up):>9} {statistics.median(rtts) * 1e6:>7.0f}us "
                f"{rtts[int(0.9 * len(rtts))] * 1e6:>7.0f}us {statistics.mean(rtts) * 1e6:>7.0f}us"
                f" {statistics.median(acks) * 1e6:>8.0f}us"
            )

        print(f"  one-way bursts, window {WINDOW}")
        print(
            f"  {'rows/msg':>9} {'msgs':>6} {'bytes/msg':>10} "
            f"{'tasks msgs/s':>13} {'tasks/s':>12} {'results msgs/s':>15} {'results/s':>12}"
        )
        to_child = lambda msg: comm.send_message_to_child("child", msg)  # noqa: E731
        for rows in args.rows:
            nmsgs, tasks, results = _nmsgs(args, rows), _tasks(rows), _results(rows)
            tic = time.perf_counter()
            await _burst(to_child, tasks, nmsgs)
            _decode(await comm.from_children.get())  # the child's Done: all tasks in
            dt_tasks = time.perf_counter() - tic

            await comm.send_message_to_child("child", Stop())  # go
            tic = time.perf_counter()
            nrows = 0
            for _ in range(nmsgs):
                nrows += _decode(await comm.from_children.get()).nresults
            dt_results = time.perf_counter() - tic
            print(
                f"  {rows:>9} {nmsgs:>6} {_nbytes(results):>10} "
                f"{nmsgs / dt_tasks:>13,.0f} {nmsgs * rows / dt_tasks:>12,.0f} "
                f"{nmsgs / dt_results:>15,.0f} {nrows / dt_results:>12,.0f}"
            )

        print("  through Sender (merge; one item per loop iteration)")
        print(
            f"  {'rows/item':>9} {'window':>6} {'items':>6}"
            f" {'task msgs':>10} {'rows/msg':>9} {'tasks/s':>11}"
            f" {'result msgs':>12} {'rows/msg':>9} {'results/s':>11}"
        )
        for rows, window, nitems in _sender_runs(args):
            sent = []  # rows of each delivered TaskUpdate
            sender = _task_sender(
                to_child, window, lambda out, sent=sent: sent.append(out.msg.ntasks)
            )
            sender.start()
            item = _tasks(rows)
            tic = time.perf_counter()
            for _ in range(nitems):  # placements arrive one per loop iteration
                sender.outbox.put_nowait(item)
                await asyncio.sleep(0)
            _decode(await comm.from_children.get())  # the child's Done: all tasks in
            dt_tasks = time.perf_counter() - tic
            await asyncio.wait_for(sender.outbox.join(), 120)
            await sender.close()

            await comm.send_message_to_child("child", Stop())  # go
            tic = time.perf_counter()
            nrows = nmsgs = 0
            while nrows < nitems * rows:
                nrows += _decode(await comm.from_children.get()).nresults
                nmsgs += 1
            dt_results = time.perf_counter() - tic
            print(
                f"  {rows:>9} {window:>6} {nitems:>6}"
                f" {len(sent):>10} {sum(sent) / len(sent):>9,.1f} {nitems * rows / dt_tasks:>11,.0f}"
                f" {nmsgs:>12} {nrows / nmsgs:>9,.1f} {nrows / dt_results:>11,.0f}"
            )
        await comm.send_message_to_child("child", Stop())
    finally:
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
        await comm.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--req-res", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--io-process", action="store_true", help="comm_io_process (req_res only)")
    p.add_argument("--n", type=int, default=2000, help="round trips per pair (after a warmup)")
    p.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 10, 100, 1000, 10000],
        help="tasks / result rows per message in the bursts",
    )
    p.add_argument(
        "--burst", type=int, default=200_000, help="rows per burst (20 to 2000 messages)"
    )
    p.add_argument(
        "--sender-rows", type=int, nargs="+", default=[1, 100],
        help="tasks / result rows per outbox item in the Sender runs",
    )  # fmt: skip
    p.add_argument("--windows", type=int, nargs="+", default=[1, 8], help="Sender windows to run")
    run(main(p.parse_args()))
