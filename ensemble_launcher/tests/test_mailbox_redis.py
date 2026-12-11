"""RedisMailboxClient against a real redis-server (skipped without one)."""

import threading
import time

import pytest

from ensemble_launcher.comm.messages import Result, encode_result_row
from ensemble_launcher.ensemble import Task
from ensemble_launcher.ensemble.ensemble import TASK_FORMAT, decode_task, encode_task
from ensemble_launcher.mailbox import Outcome, TaskState, create_mailbox_client, new_task_id

pytestmark = pytest.mark.core


@pytest.fixture
def mb(redis_url):
    m = create_mailbox_client(redis_url, result_ttl=60)
    yield m
    m.close()


def _rec(cmd="echo hi", **kw):
    return encode_task(Task(task_id=kw.pop("task_id", "t"), nnodes=1, ppn=1, executable=cmd, **kw))


def _done(claim, data="ok"):
    return Outcome(claim, TaskState.DONE, *encode_result_row(Result(task_id="t", data=data)))


def _failed(claim, msg="boom"):
    row = encode_result_row(Result(task_id="t", success=False, exception=msg))
    return Outcome(claim, TaskState.FAILED, *row)


def test_new_task_id_is_a_uuid_hex():
    a, b = new_task_id(), new_task_id()
    assert len(a) == 32 and int(a, 16) >= 0 and a != b


def test_put_take_complete_wait(mb):
    (tid,) = mb.put([_rec("echo hi", env={"A": "1"})])
    assert mb.status([tid])[0].state == TaskState.QUEUED

    claims = mb.take("b1", 10, 0.1)
    assert [c.id for c in claims] == [tid]
    assert claims[0].fmt == TASK_FORMAT
    task = decode_task(b"u" * 16, claims[0].meta, claims[0].deep)
    assert (task.executable, task.env) == ("echo hi", {"A": "1"})

    mb.mark_submitted(claims)
    rec = mb.status([tid])[0]
    assert (rec.state, rec.attempts) == (TaskState.SUBMITTED, 1)

    mb.complete([_done(claims[0], data=42)])
    (rec,) = mb.wait([tid], timeout=1)
    assert rec.state == TaskState.DONE and rec.to_result().data == 42
    assert mb.queue_length() == 0  # acked and deleted from the stream
    assert mb.pending_of("b1") == 0


def test_take_blocks_then_returns_empty(mb):
    t0 = time.monotonic()
    assert mb.take("b1", 10, 0.2) == []
    assert time.monotonic() - t0 >= 0.15


def test_wait_wakes_every_waiter(mb):
    (tid,) = mb.put([_rec()])
    got = []
    waiters = [threading.Thread(target=lambda: got.append(mb.wait([tid], timeout=5)[0].state))
               for _ in range(3)]  # fmt: skip
    for w in waiters:
        w.start()
    time.sleep(0.2)
    (claim,) = mb.take("b1", 1, 0.1)
    mb.complete([_done(claim)])
    for w in waiters:
        w.join(timeout=5)
    assert got == [TaskState.DONE] * 3
    # a waiter that comes after the task finished returns at once
    t0 = time.monotonic()
    assert mb.wait([tid], timeout=5)[0].state == TaskState.DONE
    assert time.monotonic() - t0 < 1


def test_wait_times_out(mb):
    (tid,) = mb.put([_rec()])
    (rec,) = mb.wait([tid], timeout=0.2)
    assert not rec.terminal


def test_release_requeues(mb):
    (tid,) = mb.put([_rec()])
    (c1,) = mb.take("b1", 1, 0.1)
    mb.mark_submitted([c1])
    mb.release([c1])
    assert mb.status([tid])[0].state == TaskState.QUEUED
    assert mb.queue_length() == 1  # old entry deleted, one new one
    (c2,) = mb.take("b2", 1, 0.1)
    assert c2.id == tid and c2.entry != c1.entry and c2.attempts == 1


def test_cancel(mb):
    a, b = mb.put([_rec(), _rec()])
    (claim,) = mb.take("b1", 1, 0.1)  # takes a
    assert claim.id == a
    assert mb.cancel([a, b]) == [False, True]
    assert mb.status([b])[0].state == TaskState.CANCELLED
    assert mb.wait([b], timeout=1)[0].to_result().exception == "cancelled"
    assert mb.take("b1", 10, 0.1) == []  # b's entry is dropped, not handed out
    assert mb.queue_length() == 1  # only a's entry is left


def test_after_chain(mb):
    (a,) = mb.put([_rec()])
    (b,) = mb.put([_rec()], after=[[a]])
    (c,) = mb.put([_rec()], after=[[b]])
    assert [r.state for r in mb.status([b, c])] == [TaskState.HELD] * 2
    (ca,) = mb.take("b1", 10, 0.1)
    assert ca.id == a
    mb.complete([_done(ca)])
    assert mb.status([b])[0].state == TaskState.QUEUED
    assert mb.status([c])[0].state == TaskState.HELD
    (cb,) = mb.take("b1", 10, 0.1)
    assert cb.id == b
    mb.complete([_done(cb)])
    (cc,) = mb.take("b1", 10, 0.1)
    assert cc.id == c


def test_after_two_deps_queued_once(mb):
    a, b = mb.put([_rec(), _rec()])
    (c,) = mb.put([_rec()], after=[[a, b]])
    ca, cb = mb.take("b1", 10, 0.1)
    mb.complete([_done(ca)])
    assert mb.status([c])[0].state == TaskState.HELD
    mb.complete([_done(cb)])
    assert [x.id for x in mb.take("b1", 10, 0.1)] == [c]


def test_after_failed_dep_fails_dependents(mb):
    (a,) = mb.put([_rec()])
    (b,) = mb.put([_rec()], after=[[a]])
    (c,) = mb.put([_rec()], after=[[b]])
    (ca,) = mb.take("b1", 10, 0.1)
    mb.complete([_failed(ca)])
    recs = mb.wait([b, c], timeout=1)
    assert [r.state for r in recs] == [TaskState.FAILED] * 2
    assert "dependency" in recs[0].to_result().exception
    # a new task after a failed one fails at once
    (d,) = mb.put([_rec()], after=[[a]])
    assert mb.status([d])[0].state == TaskState.FAILED


def test_after_finished_dep_queues_at_once(mb):
    (a,) = mb.put([_rec()])
    mb.complete([_done(mb.take("b1", 1, 0.1)[0])])
    (b,) = mb.put([_rec()], after=[[a]])
    assert mb.status([b])[0].state == TaskState.QUEUED


def test_after_unknown_dep(mb):
    with pytest.raises(KeyError):
        mb.put([_rec()], after=[["t-nope"]])


def test_cancel_held_fails_its_dependents(mb):
    (a,) = mb.put([_rec()])
    (b,) = mb.put([_rec()], after=[[a]])
    (c,) = mb.put([_rec()], after=[[b]])
    assert mb.cancel([b]) == [True]
    assert mb.status([c])[0].state == TaskState.FAILED


def test_reclaim_takes_dead_bridge_tasks_only(mb):
    ids = mb.put([_rec() for _ in range(4)])
    assert mb.heartbeat("dead", 0.2) is False  # first beat: nothing before
    assert mb.heartbeat("live", 30) is False
    dead_claims = mb.take("dead", 2, 0.1)
    live_claims = mb.take("live", 2, 0.1)
    mb.mark_submitted(dead_claims + live_claims)
    assert mb.heartbeat("live", 30) is True
    time.sleep(0.4)  # "dead" stops beating; "live" keeps its long tasks

    got = mb.reclaim("new")
    assert sorted(c.id for c in got) == sorted(c.id for c in dead_claims)
    assert all(c.attempts == 1 for c in got)
    assert mb.pending_of("live") == 2  # a live bridge's (long-running) tasks stay put
    assert mb.pending_of("new") == 2
    assert mb.reclaim("new") == []  # the dead consumer is gone
    mb.complete([_done(c) for c in got + live_claims])
    assert all(r.state == TaskState.DONE for r in mb.wait(ids, timeout=1))


def test_heartbeat_reports_expiry(mb):
    assert mb.heartbeat("b", 0.1) is False
    assert mb.heartbeat("b", 0.1) is True
    time.sleep(0.25)
    assert mb.heartbeat("b", 0.1) is False  # was counted dead


def test_status_and_list(mb):
    ids = mb.put([_rec(task_id=f"name{i}") for i in range(3)])
    recs = mb.status(ids)
    assert all(r.deep is None and r.result is None for r in recs)  # not fetched
    assert [r.info()["task_id"] for r in recs] == ["name0", "name1", "name2"]
    assert mb.status(["t-unknown"]) == [None]
    assert [r.id for r in mb.list(limit=2)] == ids[::-1][:2]  # newest first
    mb.complete([_done(mb.take("b1", 1, 0.1)[0])])
    assert [r.id for r in mb.list(state=TaskState.DONE)] == [ids[0]]
    assert mb.status(ids[:1], with_task=True)[0].task().executable == "echo hi"
