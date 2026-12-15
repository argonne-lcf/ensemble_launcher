"""MailboxBridge between a RedisMailboxClient and a local one-worker cluster."""

import multiprocessing as mp
import os
import socket
import threading
import time
import uuid

import pytest
from utils import echo

from ensemble_launcher.comm.messages import IResultBatch, Result
from ensemble_launcher.config import LauncherConfig, SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.mailbox import MailboxBridge, TaskState, create_mailbox_client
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


def test_bridge_runs_tasks(redis_url, cluster, tmp_path):
    mb = create_mailbox_client(redis_url)
    outs = [str(tmp_path / f"o{i}.txt") for i in range(5)]
    _, ok = mb.put_tasks([_shell(f"echo hi{i}", stdout_file=o) for i, o in enumerate(outs)])
    _, (bad,) = mb.put_tasks([_shell("false")])
    _, (fn,) = mb.put_tasks([Task(task_id="fn", nnodes=1, ppn=1, executable=echo, args=("x",))])
    _, (after,) = mb.put_tasks([_shell("true")], after=[ok[0]])

    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        recs = mb.wait(ok + [bad, fn, after], timeout=60)
    finally:
        running.stop()

    assert [r.state for r in recs[:5]] == [TaskState.DONE] * 5
    assert [open(o).read() for o in outs] == [f"hi{i}\n" for i in range(5)]
    assert recs[5].state == TaskState.FAILED
    assert "return code 1" in recs[5].to_result().exception
    assert recs[6].state == TaskState.DONE and recs[6].to_result().data == "Hello from task x"
    assert recs[7].state == TaskState.DONE
    assert all(r.attempts == 1 for r in recs)
    assert mb.queue_length() == 0
    assert running.bridge.nsends == 4  # one message per batch
    mb.close()


def test_a_batch_goes_out_as_one_message(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch, ids = mb.put_tasks([_shell("true") for _ in range(300)])
    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        info = mb.wait_batch(batch, timeout=120)
    finally:
        running.stop()
    assert info.finished and info.counts[TaskState.DONE] == 300
    assert running.bridge.nsends == 1
    assert mb.pending_of("b1") == 0 and mb.queue_length() == 0
    mb.close()


def test_bridge_stop_releases_unfinished(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    _, ids = mb.put_tasks([_shell("sleep 30") for _ in range(2)])
    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        mb.wait(ids, timeout=1.0)  # let it take and send them
        assert [r.state for r in mb.status(ids)] == [TaskState.SUBMITTED] * 2
    finally:
        running.stop()
    assert [r.state for r in mb.status(ids)] == [TaskState.QUEUED] * 2
    assert mb.pending_of("b1") == 0 and mb.queue_length() == 1
    mb.close()


def test_dead_bridge_tasks_are_reclaimed(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    _, ids = mb.put_tasks([_shell("sleep 2") for _ in range(3)])

    a = _Running(_bridge(redis_url, cluster, "A"))
    mb.wait(ids, timeout=0.8)
    assert [r.state for r in mb.status(ids)] == [TaskState.SUBMITTED] * 3
    a.stop(release=False)  # dies holding its entry: nothing goes back to the queue
    assert mb.pending_of("A") == 1

    b = _Running(_bridge(redis_url, cluster, "B"))  # reclaims once A's beat has expired
    try:
        recs = mb.wait(ids, timeout=60)
    finally:
        b.stop()
    assert [r.state for r in recs] == [TaskState.DONE] * 3
    assert all(r.attempts == 2 for r in recs)  # sent again by B
    assert mb.pending_of("A") == 0
    mb.close()


def test_max_attempts_gives_lost(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch, (tid,) = mb.put_tasks([_shell("true")])
    # a task that already used up its attempts (e.g. kept killing its node) is not sent again
    mb.r.execute_command("BITFIELD", mb._batch_key(batch, ":a"), "SET", "u8", "#0", 3)
    running = _Running(_bridge(redis_url, cluster, "b1", max_attempts=3))
    try:
        (rec,) = mb.wait([tid], timeout=30)
    finally:
        running.stop()
    assert rec.state == TaskState.LOST and running.bridge.nsends == 0
    mb.close()


def test_results_are_written_as_they_came(redis_url, cluster, monkeypatch):
    """The bridge never unpickles a result: the payload goes to the mailbox as it arrived."""
    import cloudpickle

    mb = create_mailbox_client(redis_url)
    _, (tid,) = mb.put_tasks([Task(task_id="fn", nnodes=1, ppn=1, executable=echo, args=("y",))])

    def refuse(*a, **k):
        raise AssertionError("the bridge decoded a result")

    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        with monkeypatch.context() as m:
            m.setattr(cloudpickle, "loads", refuse)
            m.setattr("pickle.loads", refuse)
            for _ in range(600):
                if mb.status([tid])[0].terminal:
                    break
                time.sleep(0.05)
    finally:
        running.stop()
    rec = mb.status([tid], with_task=True)[0]
    assert rec.state == TaskState.DONE and rec.to_result().data == "Hello from task y"
    mb.close()


def test_a_result_not_in_flight_is_dropped(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    batch, (tid,) = mb.put_tasks([_shell("true")])
    bridge = _bridge(redis_url, cluster, "b1")
    late = IResultBatch.from_results([Result(uid=bytes.fromhex(tid), task_id="t", data=1)])
    outcomes = []
    bridge._on_results([b"identity", *late.to_byte_array()], outcomes)
    assert outcomes == [] and bridge.dropped_results == 1
    assert mb.status([tid])[0].state == TaskState.QUEUED
    mb.close()
