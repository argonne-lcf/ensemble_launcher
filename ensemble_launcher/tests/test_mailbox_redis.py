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
    assert mb.mark_submitted([claim]) == [True]  # sent: too late to cancel
    assert mb.cancel([a, b]) == [False, True]
    assert mb.status([b])[0].state == TaskState.CANCELLED
    assert mb.wait([b], timeout=1)[0].to_result().exception == "cancelled"
    assert mb.take("b1", 10, 0.1) == []  # b's entry is dropped, not handed out
    assert mb.queue_length() == 1  # only a's entry is left


def test_cancel_between_take_and_submit(mb):
    """A claimed task isn't on the cluster yet: cancel wins, and mark_submitted then says
    not to send it (its entry is dropped)."""
    (tid,) = mb.put([_rec()])
    (claim,) = mb.take("b1", 1, 0.1)
    assert _state_of(mb, tid) == TaskState.CLAIMED
    assert mb.cancel([tid]) == [True]
    assert mb.mark_submitted([claim]) == [False]
    assert _state_of(mb, tid) == TaskState.CANCELLED and mb.status([tid])[0].attempts == 0
    assert mb.queue_length() == 0 and mb.pending_of("b1") == 0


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


# ---------------------------------------------------------------------- the state machine


def _state_of(mb, tid):
    return mb.status([tid])[0].state


def _force(mb, tid, state):
    """Put a task straight into ``state`` (test setup only)."""
    mb.r.hset(mb._task_key(tid), "state", state.value)


def test_move_follows_transitions(mb):
    """Every (from, to) pair: allowed moves happen, the rest are refused and write nothing."""
    from ensemble_launcher.mailbox import TRANSITIONS

    for frm in TaskState:
        if frm == TaskState.NEW:
            continue  # never stored: only a create moves from it (test_create_*)
        for to in TaskState:
            (tid,) = mb.put([_rec()])
            _force(mb, tid, frm)
            (res,) = mb._run_moves(lambda p, tid=tid, to=to: mb._add_move(p, tid, to))
            allowed = to in TRANSITIONS.get(frm, ())
            assert res[0] == (1 if allowed else 0), (frm, to)
            assert _state_of(mb, tid) == (to if allowed else frm), (frm, to)


def test_duplicate_complete_keeps_the_first_result(mb):
    (tid,) = mb.put([_rec()])
    (c,) = mb.take("b1", 1, 0.1)
    mb.complete([_done(c, data=1)])
    mb.complete([_failed(c, msg="late duplicate")])
    rec = mb.status([tid], with_task=True)[0]
    assert rec.state == TaskState.DONE and rec.to_result().data == 1


def test_late_release_leaves_a_finished_task_finished(mb):
    (tid,) = mb.put([_rec()])
    (c,) = mb.take("b1", 1, 0.1)
    mb.complete([_done(c)])
    mb.release([c])
    assert _state_of(mb, tid) == TaskState.DONE
    assert mb.queue_length() == 0  # not queued again


# ---------------------------------------------------------------------- batches


def _counts(mb, batch):
    info = mb.batch_status(batch)
    return {s.value: c for s, c in info.counts.items() if c}


def test_batch_put_and_ids(mb):
    from ensemble_launcher.mailbox import batch_task_ids

    b = new_task_id()
    ids = mb.put([_rec(), _rec(), _rec()], batch=b)
    assert ids == batch_task_ids(b, 3) == [f"{b}-0", f"{b}-1", f"{b}-2"]
    info = mb.batch_status(b)
    assert info.n == 3 and _counts(mb, b) == {"queued": 3} and not info.finished
    assert mb.status([ids[1]])[0].batch == b
    assert mb.batch_status("nope") is None
    with pytest.raises(ValueError):
        mb.put([_rec()], ids=["x"], batch=new_task_id())  # ids are derived from the batch


def test_batch_counts_follow_every_move(mb):
    b = new_task_id()
    mb.put([_rec() for _ in range(4)], batch=b)
    claims = mb.take("b1", 3, 0.1)
    assert _counts(mb, b) == {"queued": 1, "claimed": 3}
    mb.mark_submitted(claims[1:])
    assert _counts(mb, b) == {"queued": 1, "claimed": 1, "submitted": 2}
    mb.release([claims[0]])
    assert _counts(mb, b) == {"queued": 2, "submitted": 2}  # released the claimed one
    mb.complete([_done(claims[1]), _failed(claims[2])])
    assert _counts(mb, b) == {"queued": 2, "done": 1, "failed": 1}
    mb.complete([_done(claims[1])])  # duplicate: refused, counted once
    assert _counts(mb, b) == {"queued": 2, "done": 1, "failed": 1}
    assert sum(mb.batch_status(b).counts.values()) == 4


def test_batch_bell_rings_once_finished(mb):
    b = new_task_id()
    mb.put([_rec(), _rec()], batch=b)
    claims = mb.take("b1", 2, 0.1)
    woke = []
    t = threading.Thread(target=lambda: woke.append(mb.wait_batch(b, timeout=10)))
    t.start()
    mb.complete([_done(claims[0])])
    time.sleep(0.2)
    assert t.is_alive()  # one task still open
    t0 = time.monotonic()
    mb.complete([_done(claims[1])])
    t.join(5)
    assert woke and woke[0].finished and time.monotonic() - t0 < 1.0
    assert (
        mb.r.ttl(mb._batch_key(b)) > 0 and mb.r.ttl(mb._batch_key(b) + ":w") > 0
    )  # expires with results
    assert mb.wait_batch(b, timeout=0.1).finished  # later waiters return at once


def test_batch_wait_times_out(mb):
    b = new_task_id()
    mb.put([_rec()], batch=b)
    t0 = time.monotonic()
    info = mb.wait_batch(b, timeout=0.3)
    assert not info.finished and time.monotonic() - t0 < 1.5


def test_cancel_batch_only_what_has_not_started(mb):
    b = new_task_id()
    ids = mb.put([_rec(), _rec(), _rec()], batch=b)
    (c,) = mb.take("b1", 1, 0.1)
    assert c.id == ids[0]
    mb.mark_submitted([c])
    assert mb.cancel_batch(b) == (2, 3)
    assert _counts(mb, b) == {"submitted": 1, "cancelled": 2}
    mb.complete([_done(c)])
    assert mb.batch_status(b).finished
    assert mb.cancel_batch("nope") is None


def test_batch_with_deps(mb):
    """A held task counts as held, then queued; a dep failing fails it (counted failed); a
    task created failed (its dep had already failed) is counted at put."""
    (dep,) = mb.put([_rec()])
    b = new_task_id()
    ids = mb.put([_rec(), _rec()], after=[[], [dep]], batch=b)
    assert _counts(mb, b) == {"queued": 1, "held": 1}
    claims = {c.id: c for c in mb.take("b1", 10, 0.1)}
    mb.complete([_failed(claims[dep])])
    assert _state_of(mb, ids[1]) == TaskState.FAILED
    assert _counts(mb, b) == {"claimed": 1, "failed": 1}
    mb.complete([_done(claims[ids[0]])])
    assert mb.batch_status(b).finished

    b2 = new_task_id()
    mb.put([_rec()], after=[[dep]], batch=b2)  # dep already failed: created failed
    assert _counts(mb, b2) == {"failed": 1}
    assert mb.wait_batch(b2, timeout=1).finished


def test_cancel_held_in_batch(mb):
    (dep,) = mb.put([_rec()])
    b = new_task_id()
    (tid,) = mb.put([_rec()], after=[[dep]], batch=b)
    assert mb.cancel([tid]) == [True]
    assert _counts(mb, b) == {"cancelled": 1}
    assert not mb.r.sismember(mb._held, tid)  # leaving held drops it from the held set


def test_move_survives_script_flush(mb):
    """The server lost the script (restart, SCRIPT FLUSH): the next move loads it again."""
    (tid,) = mb.put([_rec()])
    mb.r.script_flush()
    (c,) = mb.take("b1", 1, 0.1)
    assert c.id == tid and _state_of(mb, tid) == TaskState.CLAIMED


def test_create_is_refused_if_the_task_exists(mb):
    (tid,) = mb.put([_rec("echo first")])
    with pytest.raises(ValueError, match="already exists"):
        mb.put([_rec("echo second")], ids=[tid])
    (c,) = mb.take("b1", 10, 0.1)
    assert decode_task(b"u" * 16, c.meta, c.deep).executable == "echo first"
    assert mb.queue_length() == 1  # the refused create added no entry


def test_cascade_settles_in_one_call(mb):
    """a <- b <- c <- d: failing a fails b, c and d inside complete's one script call."""
    (a,) = mb.put([_rec()])
    (b,) = mb.put([_rec()], after=[[a]])
    (c,) = mb.put([_rec()], after=[[b]])
    (d,) = mb.put([_rec()], after=[[c, a]])
    (ca,) = mb.take("b1", 10, 0.1)
    mb.complete([_failed(ca)])
    recs = mb.status([b, c, d])
    assert [r.state for r in recs] == [TaskState.FAILED] * 3
    # d is settled as soon as a fails (c still held then), so its reason names a
    assert [r.error for r in recs] == [f"dependency {x} did not succeed" for x in (a, b, a)]
    assert mb.r.scard(mb._held) == 0
    assert mb.take("b1", 10, 0.1) == []  # nothing was queued on the way


def test_put_counts_new_until_created(mb):
    b = new_task_id()
    mb.put([_rec(), _rec()], batch=b)
    h = {
        k.decode(): int(v)
        for k, v in mb.r.hgetall(mb._batch_key(b)).items()
        if k != b"submitted_at"
    }
    assert h == {"n": 2, "new": 0, "queued": 2}


def test_wait_leaves_the_doorbell_as_it_was(mb):
    """BLMOVE onto the same list rotates the token: it stays, with its expiry."""
    (tid,) = mb.put([_rec()])
    (c,) = mb.take("b1", 1, 0.1)
    mb.complete([_done(c)])
    bell = mb._doorbell_key(tid)
    ttl = mb.r.ttl(bell)
    for _ in range(3):
        mb.wait([tid], timeout=1)
    assert mb.r.llen(bell) == 1 and 0 < mb.r.ttl(bell) <= ttl
