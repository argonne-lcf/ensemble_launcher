"""MailboxBridge between a RedisMailboxClient and a local one-worker cluster."""

import multiprocessing as mp
import os
import socket
import threading
import time
import uuid

import pytest
from utils import echo

from ensemble_launcher.comm.messages import IResultBatch, Result, decode_result_row
from ensemble_launcher.config import LauncherConfig, SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.mailbox import (
    CODE_STATE,
    STATE_CODE,
    MailboxBridge,
    TaskState,
    create_mailbox_client,
)
from ensemble_launcher.orchestrator import AsyncWorker
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

pytestmark = pytest.mark.core


def start_cluster_worker(ckpt_dir: str, ncpus: int = 4) -> mp.Process:
    """A cluster-mode worker named "test" (same as test_cluster.py)."""
    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=ncpus, cpus=list(range(1, ncpus + 1)))
    )
    w = AsyncWorker(
        "test",
        LauncherConfig(
            task_executor_name="async_processpool",
            comm_name="async_zmq",
            report_interval=100.0,
            cluster=True,
            checkpoint_dir=ckpt_dir,
            result_flush_interval=0.1,
        ),
        JobResource(resources=[sys_info], nodes=[socket.gethostname()]),
    )
    process = mp.Process(target=w.create_an_event_loop)
    process.start()
    return process


@pytest.fixture(scope="module")
def cluster():
    ckpt = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    proc = start_cluster_worker(ckpt)
    yield ckpt
    proc.terminate()
    proc.join(timeout=10)


class _Running:
    def __init__(self, bridge: MailboxBridge):
        self.bridge = bridge
        self.thread = threading.Thread(target=bridge.run, daemon=True)
        self.thread.start()
        assert bridge.started.wait(60), "bridge did not start"

    def stop(self, release=True):
        self.bridge.stop(release=release)
        self.thread.join(timeout=30)
        assert not self.thread.is_alive()


def _bridge(redis_url, ckpt, consumer, **kw):
    return MailboxBridge(create_mailbox_client(redis_url), ckpt, node_id="test", consumer=consumer,
                         heartbeat_s=0.3, dead_after_s=1.0, block_s=0.1, **kw)  # fmt: skip


def _shell(cmd, **kw):
    return Task(task_id="t", nnodes=1, ppn=1, executable=cmd, **kw)


def _state(mb, batch, row=0):
    return CODE_STATE[int(mb.row_states(batch, [row])[1][0])]


def test_bridge_runs_tasks(redis_url, cluster, tmp_path):
    mb = create_mailbox_client(redis_url)
    outs = [str(tmp_path / f"o{i}.txt") for i in range(5)]
    ok = mb.put_tasks([_shell(f"echo hi{i}", stdout_file=o) for i, o in enumerate(outs)])
    bad = mb.put_tasks([_shell("false")])
    fn = mb.put_tasks([Task(task_id="fn", nnodes=1, ppn=1, executable=echo, args=("x",))])
    after = mb.put_tasks([_shell("true")], after=[ok])

    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        infos = [mb.wait(b, timeout=60) for b in (ok, bad, fn, after)]
    finally:
        running.stop()

    assert all(i.finished for i in infos)
    assert infos[0].counts[TaskState.DONE] == 5
    assert [open(o).read() for o in outs] == [f"hi{i}\n" for i in range(5)]
    res = mb.results(bad)
    assert res.state(0) == TaskState.FAILED and "return code 1" in res.result(0).exception
    res = mb.results(fn)
    assert res.state(0) == TaskState.DONE and res.result(0).data == "Hello from task x"
    assert _state(mb, after) == TaskState.DONE
    assert all(list(mb.row_states(b)[2]) == [1] * mb.status(b).n for b in (ok, bad, fn, after))
    assert mb.queue_length() == 0
    assert running.bridge.nsends == 4  # one message per batch
    mb.close()


def test_a_batch_goes_out_as_one_message(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch = mb.put_tasks([_shell("true") for _ in range(300)])
    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        info = mb.wait(batch, timeout=120)
    finally:
        running.stop()
    assert info.finished and info.counts[TaskState.DONE] == 300
    assert running.bridge.nsends == 1
    assert mb.pending_of("b1") == 0 and mb.queue_length() == 0
    res = mb.results(batch)
    assert all(res.result(i).success for i in range(300))
    mb.close()


def test_bridge_stop_releases_unfinished(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch = mb.put_tasks([_shell("sleep 30") for _ in range(2)])
    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        mb.wait(batch, timeout=1.0)  # let it take and send them
        assert _state(mb, batch, 0) == _state(mb, batch, 1) == TaskState.SUBMITTED
    finally:
        running.stop()
    assert _state(mb, batch, 0) == _state(mb, batch, 1) == TaskState.QUEUED
    assert mb.pending_of("b1") == 0 and mb.queue_length() == 1
    mb.close()


def test_dead_bridge_tasks_are_reclaimed(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch = mb.put_tasks([_shell("sleep 2") for _ in range(3)])

    a = _Running(_bridge(redis_url, cluster, "A"))
    mb.wait(batch, timeout=0.8)
    assert mb.status(batch).counts[TaskState.SUBMITTED] == 3
    a.stop(release=False)  # dies holding its entry: nothing goes back to the queue
    assert mb.pending_of("A") == 1

    b = _Running(_bridge(redis_url, cluster, "B"))  # reclaims once A's beat has expired
    try:
        info = mb.wait(batch, timeout=60)
    finally:
        b.stop()
    assert info.counts[TaskState.DONE] == 3
    assert list(mb.row_states(batch)[2]) == [2, 2, 2]  # sent again by B
    assert mb.pending_of("A") == 0
    mb.close()


def test_max_attempts_gives_lost(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch = mb.put_tasks([_shell("true")])
    # a task that already used up its attempts (e.g. kept killing its node) is not sent again
    for k in (1, 2, 3):  # attempts: row 0 set in the bitmaps "sent at least k times"
        mb.r.setbit(mb._batch_key(batch, f":a{k}"), 0, 1)
    mb.r.hset(mb._batch_key(batch), "amax", 3)
    running = _Running(_bridge(redis_url, cluster, "b1", max_attempts=3))
    try:
        mb.wait(batch, timeout=30)
    finally:
        running.stop()
    assert _state(mb, batch) == TaskState.LOST and running.bridge.nsends == 0
    mb.close()


def test_results_are_written_as_they_came(redis_url, cluster, monkeypatch):
    """The bridge never unpickles a result: the payload goes to the mailbox as it arrived."""
    import cloudpickle

    mb = create_mailbox_client(redis_url)
    batch = mb.put_tasks([Task(task_id="fn", nnodes=1, ppn=1, executable=echo, args=("y",))])

    def refuse(*a, **k):
        raise AssertionError("the bridge decoded a result")

    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        with monkeypatch.context() as m:
            m.setattr(cloudpickle, "loads", refuse)
            m.setattr("pickle.loads", refuse)
            for _ in range(600):
                if mb.status(batch).finished:
                    break
                time.sleep(0.05)
    finally:
        running.stop()
    res = mb.results(batch)
    assert res.state(0) == TaskState.DONE and res.result(0).data == "Hello from task y"
    mb.close()


def _in_flight(bridge, entry, batch, uids_rows):
    bridge._inflight_entry[entry] = (batch, dict(uids_rows))
    for u, _ in uids_rows:
        bridge._inflight_uid[u] = entry


def test_one_message_is_split_per_batch(redis_url, cluster):
    """Results of two batches in one message: a chunk each, rows and payloads as they came,
    and an entry's ack only once none of its rows is out."""
    bridge = _bridge(redis_url, cluster, "b1")
    u = [os.urandom(16) for _ in range(5)]
    _in_flight(bridge, "e1", "B1", [(u[0], 4), (u[1], 7)])
    _in_flight(bridge, "e2", "B2", [(u[2], 0), (u[3], 1), (u[4], 2)])
    msg = IResultBatch.from_results(
        [Result(uid=u[i], task_id="t", data=i, success=i != 3) for i in (3, 0, 1, 2)]
    )
    chunks = []
    bridge._on_results([b"identity", *msg.to_byte_array()], chunks)
    by = {c.batch: c for c in chunks}
    assert list(by["B1"].rows) == [4, 7] and by["B1"].acks == ["e1"]
    assert list(by["B2"].rows) == [1, 0] and by["B2"].acks == []  # u[4] still out
    assert by["B2"].states == bytes([STATE_CODE[TaskState.FAILED], STATE_CODE[TaskState.DONE]])
    c = by["B1"]
    assert [decode_result_row(True, c.payload[c.offsets[i] : c.offsets[i + 1]]).data
            for i in range(2)] == [0, 1]  # fmt: skip


def test_a_result_not_in_flight_is_dropped(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch = mb.put_tasks([_shell("true")])
    bridge = _bridge(redis_url, cluster, "b1")
    late = IResultBatch.from_results([Result(uid=os.urandom(16), task_id="t", data=1)])
    chunks = []
    bridge._on_results([b"identity", *late.to_byte_array()], chunks)
    assert chunks == [] and bridge.dropped_results == 1
    assert _state(mb, batch) == TaskState.QUEUED
    mb.close()
