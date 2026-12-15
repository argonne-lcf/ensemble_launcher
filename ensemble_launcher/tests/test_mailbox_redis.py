"""RedisMailboxClient against a real redis-server (skipped without one)."""

import threading
import time

import numpy as np
import pytest

from ensemble_launcher.comm.messages import Result, TaskUpdate, encode_result_row
from ensemble_launcher.ensemble import Task
from ensemble_launcher.ensemble.ensemble import TASK_FORMAT
from ensemble_launcher.mailbox import (
    STATE_CODE,
    TRANSITIONS,
    Outcome,
    TaskState,
    create_mailbox_client,
    new_batch_id,
)

pytestmark = pytest.mark.core

MAX = 3  # max_attempts


@pytest.fixture
def mb(redis_url):
    m = create_mailbox_client(redis_url, result_ttl=60)
    yield m
    m.close()


def _task(cmd="echo hi", **kw):
    return Task(task_id=kw.pop("task_id", "t"), nnodes=1, ppn=1, executable=cmd, **kw)


def _put(mb, n=1, after=(), batch=None, **kw):
    """Put n tasks as one batch: (batch, ids)."""
    return mb.put_tasks([_task(**kw) for _ in range(n)], after=after, batch=batch)


def _take(mb, consumer="b1", block_s=0.1):
    return mb.take(consumer, block_s, MAX)


def _rows(claim):
    return list(range(claim.n)) if claim.rows is None else [int(r) for r in claim.rows]


def _finish(mb, claim, ok=True, data="ok", rows=None, ack=None):
    """Complete ``rows`` of a claim (default all of them, acking its entry with the last)."""
    rows = _rows(claim) if rows is None else rows
    ack = (rows == _rows(claim)) if ack is None else ack
    if ok:
        payload = encode_result_row(Result(task_id="t", data=data))[1]
    else:
        payload = encode_result_row(Result(task_id="t", success=False, exception=data))[1]
    state = TaskState.DONE if ok else TaskState.FAILED
    mb.complete([Outcome(claim.batch, r, state, ok, payload,
                         claim.entry if ack and i == len(rows) - 1 else None)
                 for i, r in enumerate(rows)])  # fmt: skip


def _state_of(mb, tid):
    return mb.status([tid])[0].state


def _counts(mb, batch):
    info = mb.batch_status(batch)
    return {s.value: c for s, c in info.counts.items() if c}


# ---------------------------------------------------------------------- put / take / complete


def test_put_take_complete_wait(mb):
    tasks = [_task("echo hi", env={"A": str(i)}) for i in range(3)]
    frames = TaskUpdate.from_tasks(tasks).to_byte_array()
    batch = new_batch_id()
    ids = mb.put(frames, batch)
    assert ids == [t.uid.hex() for t in tasks]  # a task's id is its uid
    assert [r.state for r in mb.status(ids)] == [TaskState.QUEUED] * 3
    assert mb.queue_length() == 1  # one entry for the whole batch

    claim = _take(mb)
    assert (claim.batch, claim.rows, claim.n) == (batch, None, 3)
    assert claim.frames_to_send() is claim.frames  # sent as put
    assert [bytes(a) for a in claim.frames] == [bytes(a) for a in frames]
    assert claim.uids() == [t.uid for t in tasks]
    back = TaskUpdate.from_byte_array(claim.frames).to_tasks()
    assert [(t.executable, t.env) for t in back] == [("echo hi", {"A": str(i)}) for i in range(3)]

    recs = mb.status(ids)
    assert all((r.state, r.attempts, r.batch) == (TaskState.SUBMITTED, 1, batch) for r in recs)
    assert [r.row for r in recs] == [0, 1, 2]

    _finish(mb, claim, data=42)
    recs = mb.wait(ids, timeout=1)
    assert all(r.state == TaskState.DONE and r.to_result().data == 42 for r in recs)
    assert mb.queue_length() == 0  # acked and deleted from the stream
    assert mb.pending_of("b1") == 0


def test_put_rejects_bad_input(mb):
    with pytest.raises(ValueError):
        mb.put_tasks([])
    batch, _ = _put(mb)
    with pytest.raises(ValueError, match="already exists"):
        _put(mb, batch=batch)
    assert mb.queue_length() == 1  # the refused put added no entry


def test_take_blocks_then_returns_none(mb):
    t0 = time.monotonic()
    assert _take(mb, block_s=0.2) is None
    assert time.monotonic() - t0 >= 0.15


def test_wait_wakes_every_waiter(mb):
    _, (tid,) = _put(mb)
    got = []
    waiters = [threading.Thread(target=lambda: got.append(mb.wait([tid], timeout=5)[0].state))
               for _ in range(3)]  # fmt: skip
    for w in waiters:
        w.start()
    time.sleep(0.2)
    _finish(mb, _take(mb))
    for w in waiters:
        w.join(timeout=5)
    assert got == [TaskState.DONE] * 3
    # a waiter that comes after the task finished returns at once
    t0 = time.monotonic()
    assert mb.wait([tid], timeout=5)[0].state == TaskState.DONE
    assert time.monotonic() - t0 < 1


def test_wait_times_out(mb):
    _, (tid,) = _put(mb)
    (rec,) = mb.wait([tid], timeout=0.2)
    assert not rec.terminal


def test_wait_leaves_the_doorbell_as_it_was(mb):
    """BLMOVE onto the same list rotates the token: it stays, with its expiry."""
    _, (tid,) = _put(mb)
    _finish(mb, _take(mb))
    bell = mb._doorbell_key(bytes.fromhex(tid))
    ttl = mb.r.ttl(bell)
    for _ in range(3):
        mb.wait([tid], timeout=1)
    assert mb.r.llen(bell) == 1 and 0 < mb.r.ttl(bell) <= ttl


def test_release_requeues_only_the_rows_left(mb):
    batch, ids = _put(mb, 5)
    c1 = _take(mb)
    _finish(mb, c1, rows=[0, 1])
    mb.release([(c1.entry, batch, [2, 3, 4])])
    assert [r.state for r in mb.status(ids)] == [TaskState.DONE] * 2 + [TaskState.QUEUED] * 3
    assert mb.queue_length() == 1  # old entry deleted, one new one
    assert mb.pending_of("b1") == 0
    c2 = _take(mb, "b2")
    assert c2.entry != c1.entry and list(c2.rows) == [2, 3, 4]
    assert [u.hex() for u in c2.uids()] == ids[2:]
    sent = TaskUpdate.from_byte_array(c2.frames_to_send())
    assert [u.hex() for u in sent.uids()] == ids[2:]
    assert [r.attempts for r in mb.status(ids)] == [1, 1, 2, 2, 2]
    _finish(mb, c2)
    assert mb.batch_status(batch).finished and mb.queue_length() == 0


def test_duplicate_complete_keeps_the_first_result(mb):
    _, (tid,) = _put(mb)
    c = _take(mb)
    _finish(mb, c, data=1)
    _finish(mb, c, ok=False, data="late duplicate")
    rec = mb.status([tid], with_task=True)[0]
    assert rec.state == TaskState.DONE and rec.to_result().data == 1


# ---------------------------------------------------------------------- cancel


def test_cancel(mb):
    _, (a,) = _put(mb)
    _, (b,) = _put(mb)
    claim = _take(mb)  # takes a: sent, too late to cancel
    assert claim.uids() == [bytes.fromhex(a)]
    assert mb.cancel([a, b, "nope", "00" * 16]) == [False, True, False, False]
    assert _state_of(mb, b) == TaskState.CANCELLED
    assert mb.wait([b], timeout=1)[0].to_result().exception == "cancelled"
    assert _take(mb) is None  # b's entry is dropped, not handed out
    assert mb.queue_length() == 1  # only a's entry is left


def test_cancel_between_read_and_take(mb):
    """A task cancelled after its entry was read but before the take move is not sent; an
    entry with nothing left is dropped and the next one taken."""
    _, (a,) = _put(mb)
    _, (b,) = _put(mb)
    assert mb.cancel([a]) == [True]
    claim = _take(mb)  # a's entry comes first: nothing to send, so b's is taken
    assert claim.uids() == [bytes.fromhex(b)]
    assert mb.status([a])[0].attempts == 0
    assert mb.queue_length() == 1 and mb.pending_of("b1") == 1


def test_cancel_some_rows_of_a_batch(mb):
    batch, ids = _put(mb, 4)
    assert mb.cancel([ids[1], ids[3]]) == [True, True]
    claim = _take(mb)
    assert list(claim.rows) == [0, 2]
    _finish(mb, claim)
    assert _counts(mb, batch) == {"done": 2, "cancelled": 2} and mb.batch_status(batch).finished


# ---------------------------------------------------------------------- dependencies


def test_after_chain(mb):
    _, (a,) = _put(mb)
    _, (b,) = _put(mb, after=[a])
    _, (c,) = _put(mb, after=[b])
    assert [r.state for r in mb.status([b, c])] == [TaskState.HELD] * 2
    assert mb.status([b])[0].after == [a]
    ca = _take(mb)
    assert ca.uids() == [bytes.fromhex(a)]
    assert _take(mb, block_s=0) is None  # b and c are held
    _finish(mb, ca)
    assert _state_of(mb, b) == TaskState.QUEUED and _state_of(mb, c) == TaskState.HELD
    cb = _take(mb)
    assert cb.uids() == [bytes.fromhex(b)]
    _finish(mb, cb)
    assert _take(mb).uids() == [bytes.fromhex(c)]


def test_after_two_deps_queued_once(mb):
    _, (a, b) = _put(mb, 2)
    batch, ids = _put(mb, 3, after=[a, b])
    claim = _take(mb)
    _finish(mb, claim, rows=[0])
    assert _counts(mb, batch) == {"held": 3}
    _finish(mb, claim, rows=[1], ack=True)
    assert _counts(mb, batch) == {"queued": 3}
    held = _take(mb)
    assert held.batch == batch and held.rows is None
    assert mb.queue_length() == 1  # queued once


def test_after_failed_dep_fails_dependents(mb):
    _, (a,) = _put(mb)
    _, (b,) = _put(mb, after=[a])
    _, (c,) = _put(mb, after=[b])
    _finish(mb, _take(mb), ok=False)
    recs = mb.wait([b, c], timeout=1)
    assert [r.state for r in recs] == [TaskState.FAILED] * 2
    assert "dependency" in recs[0].to_result().exception
    # a new batch after a failed task fails at once
    batch, (d,) = _put(mb, after=[a])
    assert _state_of(mb, d) == TaskState.FAILED and mb.batch_status(batch).finished


def test_after_finished_dep_queues_at_once(mb):
    _, (a,) = _put(mb)
    _finish(mb, _take(mb))
    _, (b,) = _put(mb, after=[a])
    assert _state_of(mb, b) == TaskState.QUEUED


def test_after_unknown_dep(mb):
    with pytest.raises(KeyError):
        _put(mb, after=["t-nope"])
    with pytest.raises(KeyError):
        _put(mb, after=["00" * 16])
    assert mb.queue_length() == 0


def test_after_batch(mb):
    """A batch id in `after`: held until every task of that batch is done."""
    a, ids = _put(mb, 3)
    batch, (b,) = _put(mb, after=[a])
    assert _state_of(mb, b) == TaskState.HELD
    assert mb.status([b])[0].after == [a]
    claim = _take(mb)
    _finish(mb, claim, rows=[0, 1])
    assert _state_of(mb, b) == TaskState.HELD  # one task of `a` still out
    _finish(mb, claim, rows=[2], ack=True)
    assert _state_of(mb, b) == TaskState.QUEUED
    assert _take(mb).batch == batch


def test_after_batch_fails_at_its_first_failure(mb):
    """A batch dependency fails as soon as one of its tasks does, not when it finishes."""
    a, _ = _put(mb, 2)
    _, (b,) = _put(mb, after=[a])
    claim = _take(mb)
    _finish(mb, claim, ok=False, rows=[0], ack=False)  # row 1 is still submitted
    rec = mb.wait([b], timeout=1)[0]
    assert rec.state == TaskState.FAILED
    assert f"dependency batch {a} did not succeed" in rec.to_result().exception
    # and a new batch after it fails at once
    _, (c,) = _put(mb, after=[a])
    assert _state_of(mb, c) == TaskState.FAILED


def test_after_task_and_batch(mb):
    """Task and batch dependencies together; a finished batch counts at once."""
    done, _ = _put(mb, 2)
    _finish(mb, _take(mb))
    _, (t,) = _put(mb)
    _, (b,) = _put(mb, after=[done, t])
    assert _state_of(mb, b) == TaskState.HELD  # `done` is done; t is not
    assert sorted(mb.status([b])[0].after) == sorted([done, t])
    _finish(mb, _take(mb))  # t
    assert _state_of(mb, b) == TaskState.QUEUED


def test_cancel_held_row_and_dependents_of_a_cancelled_task(mb):
    _, (a,) = _put(mb)
    batch, ids = _put(mb, 2, after=[a])
    _, (c,) = _put(mb, after=[ids[0]])
    assert mb.cancel([ids[0]]) == [True]  # a held row can be cancelled
    assert _state_of(mb, c) == TaskState.FAILED  # its dependent fails
    _finish(mb, _take(mb))  # a: the held batch is queued, without the cancelled row
    claim = _take(mb)
    assert claim.batch == batch and list(claim.rows) == [1]


def test_cascade_settles_in_one_call(mb):
    """a <- b <- c <- d: failing a fails b, c and d inside complete's one script call."""
    _, (a,) = _put(mb)
    _, (b,) = _put(mb, after=[a])
    _, (c,) = _put(mb, after=[b])
    _, (d,) = _put(mb, after=[c, a])
    _finish(mb, _take(mb), ok=False)
    recs = mb.status([b, c, d])
    assert [r.state for r in recs] == [TaskState.FAILED] * 3
    # d is settled as soon as a fails (c still held then), so its reason names a
    assert [r.error for r in recs] == [f"dependency {x} did not succeed" for x in (a, b, a)]
    assert mb.r.scard(mb._key("held")) == 0
    assert _take(mb, block_s=0) is None  # nothing was queued on the way


# ---------------------------------------------------------------------- bridges


def test_reclaim_takes_dead_bridge_entries_only(mb):
    _, dead_ids = _put(mb, 2)
    _, live_ids = _put(mb, 2)
    assert mb.heartbeat("dead", 0.2) is False  # first beat: nothing before
    assert mb.heartbeat("live", 30) is False
    dead_claim = _take(mb, "dead")
    live_claim = _take(mb, "live")
    assert mb.heartbeat("live", 30) is True
    time.sleep(0.4)  # "dead" stops beating; "live" keeps its long tasks

    got = mb.reclaim("new", MAX)
    assert [c.uids() for c in got] == [dead_claim.uids()] and got[0].rows is None
    assert [r.attempts for r in mb.status(dead_ids)] == [2, 2]  # sent again
    assert mb.pending_of("live") == 1  # a live bridge's (long-running) entry stays put
    assert mb.pending_of("new") == 1
    assert mb.reclaim("new", MAX) == []  # the dead consumer is gone
    _finish(mb, got[0])
    _finish(mb, live_claim)
    assert all(r.state == TaskState.DONE for r in mb.wait(dead_ids + live_ids, timeout=1))


def test_reclaim_resends_only_unfinished_rows(mb):
    batch, ids = _put(mb, 3)
    mb.heartbeat("dead", 0.2)
    c = _take(mb, "dead")
    _finish(mb, c, rows=[1])  # one result made it before the bridge died
    time.sleep(0.4)
    (got,) = mb.reclaim("new", MAX)
    assert list(got.rows) == [0, 2] and got.entry == c.entry


def test_max_attempts_gives_lost(mb):
    _, ids = _put(mb, 2)
    for i in range(MAX):
        c = _take(mb)
        mb.release([(c.entry, c.batch, _rows(c))])
    assert _take(mb, block_s=0) is None  # used up: lost at take, nothing sent
    recs = mb.status(ids, with_task=True)
    assert [r.state for r in recs] == [TaskState.LOST] * 2
    assert recs[0].attempts == MAX and "lost after 3 attempt(s)" in recs[0].to_result().exception
    assert mb.queue_length() == 0


def test_format_mismatch_fails_at_take(mb):
    batch, (tid,) = _put(mb)
    mb.r.hset(mb._batch_key(batch), "fmt", "v0:other")
    assert _take(mb, block_s=0) is None
    rec = mb.status([tid], with_task=True)[0]
    assert rec.state == TaskState.FAILED and "format mismatch" in rec.to_result().exception


def test_heartbeat_reports_expiry(mb):
    assert mb.heartbeat("b", 0.1) is False
    assert mb.heartbeat("b", 0.1) is True
    time.sleep(0.25)
    assert mb.heartbeat("b", 0.1) is False  # was counted dead


# ---------------------------------------------------------------------- readers


def test_status_list_and_task(mb):
    _, ids = mb.put_tasks([_task(task_id=f"name{i}") for i in range(3)])
    _, (later,) = _put(mb, task_id="later")
    recs = mb.status(ids)
    assert all(r.result is None for r in recs)  # not fetched
    assert [i["task_id"] for i in mb.task_info(recs)] == ["name0", "name1", "name2"]
    assert mb.task_info([None]) == [{}]
    assert mb.status(["t-unknown", "00" * 16]) == [None, None]
    assert [r.id for r in mb.list(limit=3)] == [later, ids[2], ids[1]]  # newest first
    claim = _take(mb)
    _finish(mb, claim, rows=[0], ack=False)
    assert [r.id for r in mb.list(state=TaskState.DONE)] == [ids[0]]
    task = mb.task(ids[1])
    assert (task.executable, task.task_id, task.uid) == ("echo hi", "name1", bytes.fromhex(ids[1]))
    assert mb.task("nope") is None


def test_batch_tasks(mb):
    batch, ids = _put(mb, 5)
    assert mb.batch_tasks(batch) == [(i, TaskState.QUEUED) for i in ids]
    mb.cancel([ids[1], ids[4]])
    assert mb.batch_tasks(batch, state=TaskState.CANCELLED) == [
        (ids[1], TaskState.CANCELLED), (ids[4], TaskState.CANCELLED)]  # fmt: skip
    assert [i for i, _ in mb.batch_tasks(batch, offset=2, limit=2)] == ids[2:4]
    assert mb.batch_tasks("nope") == []


# ---------------------------------------------------------------------- the state machine


def _force(mb, batch, row, state):
    """Put a task straight into ``state`` (test setup only)."""
    mb.r.execute_command("BITFIELD", mb._batch_key(batch, ":s"), "SET", "u8", f"#{row}",
                         STATE_CODE[state])  # fmt: skip


def test_move_follows_transitions(mb):
    """Every (from, to) pair: allowed moves happen, the rest are refused and write nothing."""
    for frm in TaskState:
        if frm == TaskState.NEW:
            continue  # never stored: only a create moves from it
        for to in TaskState:
            batch, (tid,) = _put(mb)
            _force(mb, batch, 0, frm)
            (res,) = mb._run(lambda p, b=batch, to=to: mb._add_move(
                p, b, to, [0], max_attempts=10, fmt=TASK_FORMAT))  # fmt: skip
            allowed = to in TRANSITIONS.get(frm, ())
            assert int(res[0]) == (1 if allowed else 0), (frm, to)
            assert _state_of(mb, tid) == (to if allowed else frm), (frm, to)


def test_states_survive_odd_and_large_batches(mb):
    """Per-row cells: neighbours are untouched, whole-string and per-cell paths agree."""
    batch, ids = _put(mb, 201)
    mb.cancel(ids[::2])  # many rows: whole-string path
    mb.cancel([ids[1]])  # one row: BITFIELD path
    states = dict(mb.batch_tasks(batch))
    assert [states[i] for i in ids[:4]] == [TaskState.CANCELLED] * 2 + [
        TaskState.CANCELLED, TaskState.QUEUED]  # fmt: skip
    assert _counts(mb, batch) == {"cancelled": 102, "queued": 99}
    claim = _take(mb)
    assert list(claim.rows) == [r for r in range(3, 201, 2)]


# ---------------------------------------------------------------------- batches


def test_batch_counts_follow_every_move(mb):
    batch, _ = _put(mb, 4)
    assert mb.batch_status(batch).n == 4 and _counts(mb, batch) == {"queued": 4}
    claim = _take(mb)
    assert _counts(mb, batch) == {"submitted": 4}
    _finish(mb, claim, rows=[0], ack=False)
    _finish(mb, claim, ok=False, rows=[1], ack=False)
    mb.release([(claim.entry, batch, [2, 3])])
    assert _counts(mb, batch) == {"queued": 2, "done": 1, "failed": 1}
    _finish(mb, claim, rows=[0], ack=False)  # duplicate: refused, counted once
    assert _counts(mb, batch) == {"queued": 2, "done": 1, "failed": 1}
    assert sum(mb.batch_status(batch).counts.values()) == 4
    assert mb.batch_status("nope") is None


def test_batch_bell_rings_once_finished(mb):
    batch, _ = _put(mb, 2)
    claim = _take(mb)
    woke = []
    t = threading.Thread(target=lambda: woke.append(mb.wait_batch(batch, timeout=10)))
    t.start()
    _finish(mb, claim, rows=[0], ack=False)
    time.sleep(0.2)
    assert t.is_alive()  # one task still open
    t0 = time.monotonic()
    _finish(mb, claim, rows=[1], ack=True)
    t.join(5)
    assert woke and woke[0].finished and time.monotonic() - t0 < 1.0
    for suffix in ("", ":w", ":s", ":a", ":f0", ":f4"):
        assert mb.r.ttl(mb._batch_key(batch, suffix)) > 0, suffix  # expires with results
    assert mb.wait_batch(batch, timeout=0.1).finished  # later waiters return at once


def test_batch_wait_times_out(mb):
    batch, _ = _put(mb)
    t0 = time.monotonic()
    info = mb.wait_batch(batch, timeout=0.3)
    assert not info.finished and time.monotonic() - t0 < 1.5


def test_cancel_batch_only_what_has_not_started(mb):
    _, (a,) = _put(mb)
    batch, ids = _put(mb, 3, after=[a])
    first = _take(mb)
    assert mb.cancel_batch(batch) == (3, 3)  # held rows can be cancelled
    _finish(mb, first)
    assert mb.batch_status(batch).finished and _take(mb, block_s=0) is None
    b2, _ = _put(mb, 2)
    c = _take(mb)
    assert mb.cancel_batch(b2) == (0, 2)  # submitted: too late
    _finish(mb, c)
    assert mb.cancel_batch("nope") is None


def test_move_survives_script_flush(mb):
    """The server lost the scripts (restart, SCRIPT FLUSH): the next call loads them again."""
    _, (tid,) = _put(mb)
    mb.r.script_flush()
    assert _take(mb).uids() == [bytes.fromhex(tid)]
    mb.r.script_flush()
    assert _state_of(mb, tid) == TaskState.SUBMITTED


def test_big_batch_is_one_entry(mb):
    batch, ids = _put(mb, 25000)  # more rows than one _INDEX chunk
    assert mb.queue_length() == 1 and _counts(mb, batch) == {"queued": 25000}
    claim = _take(mb)
    assert claim.rows is None and claim.n == 25000
    assert mb.status([ids[-1]])[0].row == 24999
    assert np.array_equal(np.frombuffer(b"".join(claim.uids()), dtype=np.uint8),
                          np.frombuffer(b"".join(bytes.fromhex(i) for i in ids), dtype=np.uint8))  # fmt: skip
