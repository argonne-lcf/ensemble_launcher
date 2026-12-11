"""MailboxBridge between a RedisMailboxClient and a local one-worker cluster."""

import multiprocessing as mp
import os
import socket
import threading
import uuid

import pytest
from utils import echo

from ensemble_launcher.config import LauncherConfig, SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.ensemble.ensemble import encode_task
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
    return encode_task(Task(task_id="t", nnodes=1, ppn=1, executable=cmd, **kw))


def test_bridge_runs_tasks(redis_url, cluster, tmp_path):
    mb = create_mailbox_client(redis_url)
    outs = [str(tmp_path / f"o{i}.txt") for i in range(5)]
    ok = mb.put([_shell(f"echo hi{i}", stdout_file=o) for i, o in enumerate(outs)])
    (bad,) = mb.put([_shell("false")])
    (fn,) = mb.put([encode_task(Task(task_id="fn", nnodes=1, ppn=1, executable=echo,
                                     args=("x",)))])  # fmt: skip
    (after,) = mb.put([_shell("true")], after=[[ok[0]]])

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
    mb.close()


def test_bridge_stop_releases_unfinished(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    ids = mb.put([_shell("sleep 30") for _ in range(2)])
    running = _Running(_bridge(redis_url, cluster, "b1"))
    try:
        mb.wait(ids, timeout=1.0)  # let it take and submit them
        assert [r.state for r in mb.status(ids)] == [TaskState.SUBMITTED] * 2
    finally:
        running.stop()
    assert [r.state for r in mb.status(ids)] == [TaskState.QUEUED] * 2
    mb.close()


def test_dead_bridge_tasks_are_reclaimed(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    ids = mb.put([_shell("sleep 2") for _ in range(3)])

    a = _Running(_bridge(redis_url, cluster, "A"))
    mb.wait(ids, timeout=0.8)
    assert [r.state for r in mb.status(ids)] == [TaskState.SUBMITTED] * 3
    a.stop(release=False)  # dies holding its claims: nothing goes back to the queue
    assert mb.pending_of("A") == 3

    b = _Running(_bridge(redis_url, cluster, "B"))  # reclaims once A's beat has expired
    try:
        recs = mb.wait(ids, timeout=60)
    finally:
        b.stop()
    assert [r.state for r in recs] == [TaskState.DONE] * 3
    assert all(r.attempts == 2 for r in recs)  # ran again on B
    assert mb.pending_of("A") == 0
    mb.close()


def test_max_attempts_gives_lost(redis_url, cluster):
    mb = create_mailbox_client(redis_url)
    (tid,) = mb.put([_shell("true")])
    # a task that already used up its attempts (e.g. kept killing its node) is not resubmitted
    mb.r.hset(f"el:t:{tid}", "attempts", 3)
    running = _Running(_bridge(redis_url, cluster, "b1", max_attempts=3))
    try:
        (rec,) = mb.wait([tid], timeout=30)
    finally:
        running.stop()
    assert rec.state == TaskState.LOST
    mb.close()
