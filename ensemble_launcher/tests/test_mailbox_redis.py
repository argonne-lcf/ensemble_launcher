"""RedisMailboxClient against a real redis-server (skipped without one)."""

import threading
import time

import numpy as np
import pytest

from ensemble_launcher.comm.messages import Result, TaskUpdate, encode_result_row
from ensemble_launcher.ensemble import Task
from ensemble_launcher.ensemble.ensemble import TASK_FORMAT
from ensemble_launcher.mailbox import (
    CODE_STATE,
    STATE_CODE,
    TRANSITIONS,
    ResultChunk,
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
    """Put n tasks as one batch: its id."""
    return mb.put_tasks([_task(**kw) for _ in range(n)], after=after, batch=batch)


def _take(mb, consumer="b1", block_s=0.1, max_attempts=None):
    return mb.take(consumer, block_s, MAX if max_attempts is None else max_attempts)


def _rows(claim):
    return list(range(claim.n)) if claim.rows is None else [int(r) for r in claim.rows]


def _chunk(batch, rows, ok=True, data="ok", acks=()):
    """A ResultChunk of ``rows``, every one ``ok`` (result ``data``) or failed."""
    if ok:
        payload = encode_result_row(Result(task_id="t", data=data))[1]
    else:
        payload = encode_result_row(Result(task_id="t", success=False, exception=data))[1]
    state = STATE_CODE[TaskState.DONE if ok else TaskState.FAILED]
    n = len(rows)
    return ResultChunk(batch, np.asarray(rows, dtype=np.int64), bytes([state]) * n,
                       payload * n, np.arange(n + 1, dtype=np.int64) * len(payload), list(acks))  # fmt: skip


def _finish(mb, claim, ok=True, data="ok", rows=None, ack=None):
    """Complete ``rows`` of a claim (default all of them, acking its entry)."""
    rows = _rows(claim) if rows is None else rows
    ack = (rows == _rows(claim)) if ack is None else ack
    mb.complete([_chunk(claim.batch, rows, ok, data, [claim.entry] if ack else [])])


def _states(mb, batch, rows=None):
    got = mb.row_states(batch, rows)
    return [CODE_STATE[int(c)] for c in got[1]]


def _counts(mb, batch):
    info = mb.status(batch)
    return {s.value: c for s, c in info.counts.items() if c}


# ---------------------------------------------------------------------- put / take / complete


def test_put_take_complete_wait(mb):
    tasks = [_task("echo hi", env={"A": str(i)}) for i in range(3)]
    frames = TaskUpdate.from_tasks(tasks).to_byte_array()
    batch = new_batch_id()
    assert mb.put(frames, batch) == batch
    assert _states(mb, batch) == [TaskState.QUEUED] * 3
    assert mb.queue_length() == 1  # one entry for the whole batch

    claim = _take(mb)
    assert (claim.batch, claim.rows, claim.n) == (batch, None, 3)
    assert claim.frames_to_send() is claim.frames  # sent as put
    assert [bytes(a) for a in claim.frames] == [bytes(a) for a in frames]
    assert claim.uids() == [t.uid for t in tasks]
    back = TaskUpdate.from_byte_array(claim.frames).to_tasks()
    assert [(t.executable, t.env) for t in back] == [("echo hi", {"A": str(i)}) for i in range(3)]
    rows, codes, tries = mb.row_states(batch)
    assert list(rows) == [0, 1, 2] and list(tries) == [1, 1, 1]
    assert {CODE_STATE[int(c)] for c in codes} == {TaskState.SUBMITTED}

    _finish(mb, claim, data=42)
    info = mb.wait(batch, timeout=1)
    assert info.finished and info.finished_at is not None
    res = mb.results(batch)
    assert [res.result(i).data for i in range(3)] == [42] * 3
    assert mb.queue_length() == 0  # acked and deleted from the stream
    assert mb.pending_of("b1") == 0


def test_no_key_per_task(mb):
    """Everything a task has lives in its batch's keys: none per task."""
    a = _put(mb, 50)
    b = _put(mb, 3, after=[a])
    _finish(mb, _take(mb))
    _finish(mb, _take(mb))
    mb.cancel(_put(mb, 2))
    kinds = {k[len(b"el:") :].split(b":")[0] for k in mb.r.scan_iter(b"el:*")}
    assert kinds <= {b"b", b"q", b"idx"}, kinds
    assert mb.status(b).finished


def test_put_rejects_bad_input(mb):
    with pytest.raises(ValueError):
        mb.put_tasks([])
    with pytest.raises(ValueError, match="32 hex"):
        mb.put_tasks([_task()], batch="nope")
    batch = _put(mb)
    with pytest.raises(ValueError, match="already exists"):
        _put(mb, batch=batch)
    assert mb.queue_length() == 1  # the refused put added no entry


def test_take_blocks_then_returns_none(mb):
    t0 = time.monotonic()
    assert _take(mb, block_s=0.2) is None
    assert time.monotonic() - t0 >= 0.15


def test_results_in_row_order_whatever_the_order_stored(mb):
    batch = _put(mb, 5)
    c = _take(mb)
    mb.complete([_chunk(batch, [3, 1], data="x")])
    mb.complete([_chunk(batch, [4], ok=False, data="bad"), _chunk(batch, [0, 2], data="y")])
    res = mb.results(batch)
    assert [res.state(i) for i in range(5)] == [TaskState.DONE] * 4 + [TaskState.FAILED]
    assert [res.result(i).data for i in range(4)] == ["y", "x", "y", "x"]
    assert res.result(4).exception == "bad" and not res.result(4).success
    sub = mb.results(batch, [4, 1, 99])  # out of range rows are left out
    assert list(sub.rows) == [4, 1] and sub.result(1).data == "x"
    assert sub.result(0).exception == "bad"
    assert mb.results("nope") is None
    _finish(mb, c, rows=[], ack=True)


def test_results_while_running(mb):
    batch = _put(mb, 3)
    c = _take(mb)
    _finish(mb, c, rows=[1], ack=False)
    res = mb.results(batch)
    assert res.result(0) is None and res.result(1).data == "ok" and res.result(2) is None


def test_big_complete_is_split_into_bounded_calls(mb, monkeypatch):
    """A complete of more rows than _ROWS_PER_SCRIPT: several script calls, the entry acked
    once with the last; every result stored."""
    import ensemble_launcher.mailbox.client.redis as mod

    monkeypatch.setattr(mod, "_ROWS_PER_SCRIPT", 7)
    batch = _put(mb, 30)
    c = _take(mb)
    rows = list(range(29, -1, -1))
    mb.complete([_chunk(batch, rows[:12]), _chunk(batch, rows[12:], acks=[c.entry])])
    assert mb.status(batch).finished and mb.queue_length() == 0
    res = mb.results(batch)
    assert all(res.result(i).data == "ok" for i in range(30))


def test_wait_wakes_every_waiter(mb):
    batch = _put(mb)
    got = []
    waiters = [threading.Thread(target=lambda: got.append(mb.wait(batch, timeout=5).finished))
               for _ in range(3)]  # fmt: skip
    for w in waiters:
        w.start()
    time.sleep(0.2)
    _finish(mb, _take(mb))
    for w in waiters:
        w.join(timeout=5)
    assert got == [True] * 3
    # a waiter that comes after the batch finished returns at once
    t0 = time.monotonic()
    assert mb.wait(batch, timeout=5).finished
    assert time.monotonic() - t0 < 1


def test_wait_times_out(mb):
    batch = _put(mb)
    t0 = time.monotonic()
    info = mb.wait(batch, timeout=0.3)
    assert not info.finished and time.monotonic() - t0 < 1.5
    assert mb.wait("nope", timeout=0.1) is None


def test_wait_leaves_the_doorbell_as_it_was(mb):
    """BLMOVE onto the same list rotates the token: it stays, with its expiry."""
    batch = _put(mb)
    _finish(mb, _take(mb))
    bell = mb._batch_key(batch, ":w")
    ttl = mb.r.ttl(bell)
    for _ in range(3):
        mb.wait(batch, timeout=1)
    assert mb.r.llen(bell) == 1 and 0 < mb.r.ttl(bell) <= ttl


def test_bell_rings_once_finished_and_keys_expire(mb):
    batch = _put(mb, 2)
    claim = _take(mb)
    woke = []
    t = threading.Thread(target=lambda: woke.append(mb.wait(batch, timeout=10)))
    t.start()
    _finish(mb, claim, rows=[0], ack=False)
    time.sleep(0.2)
    assert t.is_alive()  # one task still open
    t0 = time.monotonic()
    _finish(mb, claim, rows=[1], ack=True)
    t.join(5)
    assert woke and woke[0].finished and time.monotonic() - t0 < 1.0
    for suffix in ("", ":w", ":s:done", ":a1", ":f0", ":f4", ":r:f", ":r:o", ":r:r"):
        assert mb.r.ttl(mb._batch_key(batch, suffix)) > 0, suffix  # expire together


def test_release_requeues_only_the_rows_left(mb):
    batch = _put(mb, 5)
    c1 = _take(mb)
    _finish(mb, c1, rows=[0, 1])
    mb.release([(c1.entry, batch, [2, 3, 4])])
    assert _states(mb, batch) == [TaskState.DONE] * 2 + [TaskState.QUEUED] * 3
    assert mb.queue_length() == 1  # old entry deleted, one new one
    assert mb.pending_of("b1") == 0
    c2 = _take(mb, "b2")
    assert c2.entry != c1.entry and list(c2.rows) == [2, 3, 4]
    assert c2.uids() == c1.uids()[2:]
    sent = TaskUpdate.from_byte_array(c2.frames_to_send())
    assert sent.uids() == c1.uids()[2:]
    assert list(mb.row_states(batch)[2]) == [1, 1, 2, 2, 2]
    _finish(mb, c2)
    assert mb.status(batch).finished and mb.queue_length() == 0


def test_duplicate_complete_keeps_the_first_result(mb):
    batch = _put(mb)
    c = _take(mb)
    _finish(mb, c, data=1)
    _finish(mb, c, ok=False, data="late duplicate")
    res = mb.results(batch)
    assert res.state(0) == TaskState.DONE and res.result(0).data == 1
    assert len(res.offsets) == 2  # stored once


# ---------------------------------------------------------------------- cancel


def test_cancel(mb):
    a = _put(mb)
    b = _put(mb)
    claim = _take(mb)  # takes a: sent, too late to cancel
    assert claim.batch == a
    assert mb.cancel(a) == 0
    assert mb.cancel(b) == 1
    assert mb.cancel("nope") is None
    res = mb.results(b)
    assert res.state(0) == TaskState.CANCELLED and res.result(0).exception == "cancelled"
    assert mb.wait(b, timeout=1).finished
    assert _take(mb) is None  # b's entry is dropped, not handed out
    assert mb.queue_length() == 1  # only a's entry is left


def test_cancel_between_read_and_take(mb):
    """A batch cancelled after its entry was added but before the take move is not sent; an
    entry with nothing left is dropped and the next one taken."""
    a = _put(mb)
    b = _put(mb)
    assert mb.cancel(a) == 1
    claim = _take(mb)  # a's entry comes first: nothing to send, so b's is taken
    assert claim.batch == b
    assert list(mb.row_states(a)[2]) == [0]
    assert mb.queue_length() == 1 and mb.pending_of("b1") == 1


def test_cancel_some_rows(mb):
    batch = _put(mb, 4)
    assert mb.cancel(batch, [1, 3, 3, 9]) == 2  # a row twice and one out of range: ignored
    claim = _take(mb)
    assert list(claim.rows) == [0, 2]
    _finish(mb, claim)
    assert _counts(mb, batch) == {"done": 2, "cancelled": 2} and mb.status(batch).finished


def test_cancel_only_what_has_not_started(mb):
    a = _put(mb)
    batch = _put(mb, 3, after=[a])
    first = _take(mb)
    assert mb.cancel(batch) == 3  # held rows can be cancelled
    _finish(mb, first)
    assert mb.status(batch).finished and _take(mb, block_s=0) is None
    b2 = _put(mb, 2)
    c = _take(mb)
    assert mb.cancel(b2) == 0  # submitted: too late
    _finish(mb, c)


# ---------------------------------------------------------------------- dependencies


def test_after_chain(mb):
    a = _put(mb)
    b = _put(mb, after=[a])
    c = _put(mb, after=[b])
    assert _states(mb, b) == _states(mb, c) == [TaskState.HELD]
    assert mb.status(b).after == [a]
    ca = _take(mb)
    assert ca.batch == a
    assert _take(mb, block_s=0) is None  # b and c are held
    _finish(mb, ca)
    assert _states(mb, b) == [TaskState.QUEUED] and _states(mb, c) == [TaskState.HELD]
    cb = _take(mb)
    assert cb.batch == b
    _finish(mb, cb)
    assert _take(mb).batch == c


def test_after_two_deps_queued_once(mb):
    a = _put(mb)
    b = _put(mb)
    batch = _put(mb, 3, after=[a, b])
    _finish(mb, _take(mb))
    assert _counts(mb, batch) == {"held": 3}
    _finish(mb, _take(mb))
    assert _counts(mb, batch) == {"queued": 3}
    held = _take(mb)
    assert held.batch == batch and held.rows is None
    assert mb.queue_length() == 1  # queued once


def test_after_batch_is_held_until_all_its_tasks_are_done(mb):
    a = _put(mb, 3)
    b = _put(mb, after=[a])
    claim = _take(mb)
    _finish(mb, claim, rows=[0, 1])
    assert _states(mb, b) == [TaskState.HELD]  # one task of `a` still out
    _finish(mb, claim, rows=[2], ack=True)
    assert _states(mb, b) == [TaskState.QUEUED]
    assert _take(mb).batch == b


def test_after_failed_dep_fails_dependents(mb):
    a = _put(mb)
    b = _put(mb, after=[a])
    c = _put(mb, after=[b])
    _finish(mb, _take(mb), ok=False)
    assert mb.wait(b, timeout=1).finished and mb.wait(c, timeout=1).finished
    assert _states(mb, b) == _states(mb, c) == [TaskState.FAILED]
    assert mb.status(b).error == f"dependency {a} did not succeed"
    assert mb.results(b).result(0).exception == f"dependency {a} did not succeed"
    # a new batch after a failed one fails at once
    d = _put(mb, after=[a])
    assert _states(mb, d) == [TaskState.FAILED] and mb.status(d).finished


def test_after_batch_fails_at_its_first_failure(mb):
    """A batch dependency fails as soon as one of its tasks does, not when it finishes."""
    a = _put(mb, 2)
    b = _put(mb, after=[a])
    claim = _take(mb)
    _finish(mb, claim, ok=False, rows=[0], ack=False)  # row 1 is still submitted
    assert mb.wait(b, timeout=1).finished
    assert _states(mb, b) == [TaskState.FAILED]


def test_after_finished_dep_queues_at_once(mb):
    a = _put(mb)
    _finish(mb, _take(mb))
    b = _put(mb, after=[a])
    assert _states(mb, b) == [TaskState.QUEUED]


def test_after_unknown_dep(mb):
    with pytest.raises(KeyError):
        _put(mb, after=["t-nope"])
    with pytest.raises(KeyError):
        _put(mb, after=["00" * 16])
    assert mb.queue_length() == 0


def test_cancelled_row_fails_dependents(mb):
    a = _put(mb)
    batch = _put(mb, 2, after=[a])
    c = _put(mb, after=[batch])
    assert mb.cancel(batch, [0]) == 1  # a held row can be cancelled
    assert _states(mb, c) == [TaskState.FAILED]  # its dependents fail
    _finish(mb, _take(mb))  # a: the held batch is queued, without the cancelled row
    claim = _take(mb)
    assert claim.batch == batch and list(claim.rows) == [1]


def test_cascade_settles_in_one_call(mb):
    """a <- b <- c <- d: failing a fails b, c and d inside complete's one script call."""
    a = _put(mb)
    b = _put(mb, after=[a])
    c = _put(mb, after=[b])
    d = _put(mb, after=[c, a])
    _finish(mb, _take(mb), ok=False)
    assert [_states(mb, x) for x in (b, c, d)] == [[TaskState.FAILED]] * 3
    # d is settled as soon as a fails (c still held then), so its reason names a
    assert [mb.status(x).error for x in (b, c, d)] == [
        f"dependency {x} did not succeed" for x in (a, b, a)]  # fmt: skip
    assert mb.r.scard(mb._key("held")) == 0
    assert _take(mb, block_s=0) is None  # nothing was queued on the way


# ---------------------------------------------------------------------- bridges


def test_reclaim_takes_dead_bridge_entries_only(mb):
    dead = _put(mb, 2)
    live = _put(mb, 2)
    assert mb.heartbeat("dead", 0.2) is False  # first beat: nothing before
    assert mb.heartbeat("live", 30) is False
    dead_claim = _take(mb, "dead")
    live_claim = _take(mb, "live")
    assert mb.heartbeat("live", 30) is True
    time.sleep(0.4)  # "dead" stops beating; "live" keeps its long tasks

    got = mb.reclaim("new", MAX)
    assert [c.uids() for c in got] == [dead_claim.uids()] and got[0].rows is None
    assert list(mb.row_states(dead)[2]) == [2, 2]  # sent again
    assert mb.pending_of("live") == 1  # a live bridge's (long-running) entry stays put
    assert mb.pending_of("new") == 1
    assert mb.reclaim("new", MAX) == []  # the dead consumer is gone
    _finish(mb, got[0])
    _finish(mb, live_claim)
    assert mb.wait(dead, timeout=1).finished and mb.wait(live, timeout=1).finished


def test_reclaim_resends_only_unfinished_rows(mb):
    _put(mb, 3)
    mb.heartbeat("dead", 0.2)
    c = _take(mb, "dead")
    _finish(mb, c, rows=[1])  # one result made it before the bridge died
    time.sleep(0.4)
    (got,) = mb.reclaim("new", MAX)
    assert list(got.rows) == [0, 2] and got.entry == c.entry


def test_max_attempts_gives_lost(mb):
    batch = _put(mb, 2)
    for _ in range(MAX):
        c = _take(mb)
        mb.release([(c.entry, c.batch, _rows(c))])
    assert _take(mb, block_s=0) is None  # used up: lost at take, nothing sent
    res = mb.results(batch)
    assert [res.state(i) for i in range(2)] == [TaskState.LOST] * 2
    assert "lost after 3 attempt(s)" in res.result(0).exception
    assert mb.queue_length() == 0


def test_format_mismatch_fails_at_take(mb):
    batch = _put(mb)
    mb.r.hset(mb._batch_key(batch), "fmt", "v0:other")
    assert _take(mb, block_s=0) is None
    res = mb.results(batch)
    assert res.state(0) == TaskState.FAILED and "format mismatch" in res.result(0).exception


def test_heartbeat_reports_expiry(mb):
    assert mb.heartbeat("b", 0.1) is False
    assert mb.heartbeat("b", 0.1) is True
    time.sleep(0.25)
    assert mb.heartbeat("b", 0.1) is False  # was counted dead


# ---------------------------------------------------------------------- readers


def test_status_list_and_task(mb):
    batch = mb.put_tasks([_task(task_id=f"name{i}") for i in range(3)])
    later = _put(mb, task_id="later")
    assert [i["task_id"] for i in mb.task_info(batch, [0, 2])] == ["name0", "name2"]
    assert mb.status("t-unknown") is None and mb.status("00" * 16) is None
    assert [i.id for i in mb.list(limit=2)][:2] == [later, batch]  # newest first
    task = mb.task(batch, 1)
    assert (task.executable, task.task_id) == ("echo hi", "name1")
    assert mb.task(batch, 3) is None and mb.task("nope", 0) is None
    assert mb.row_states("nope") is None


# ---------------------------------------------------------------------- the state machine


def _force(mb, batch, row, state):
    """Put a task straight into ``state`` (test setup only): its bit cleared in every state
    bitmap, then set in the one of ``state``."""
    for s in TaskState:
        if s != TaskState.NEW:
            mb.r.setbit(mb._batch_key(batch, f":s:{s.value}"), row, int(s == state))


def _force_attempts(mb, batch, row, k):
    """Make row ``row`` look sent ``k`` times (test setup only)."""
    for i in range(1, k + 1):
        mb.r.setbit(mb._batch_key(batch, f":a{i}"), row, 1)
    mb.r.hset(
        mb._batch_key(batch), "amax", max(k, int(mb.r.hget(mb._batch_key(batch), "amax") or 0))
    )


def test_move_follows_transitions(mb):
    """Every (from, to) pair: allowed moves happen, the rest are refused and write nothing."""
    for frm in TaskState:
        if frm == TaskState.NEW:
            continue  # never stored: only a create moves from it
        for to in TaskState:
            batch = _put(mb)
            _force(mb, batch, 0, frm)
            (res,) = mb._run(lambda p, b=batch, to=to: mb._add_move(
                p, b, to, [0], max_attempts=10, fmt=TASK_FORMAT))  # fmt: skip
            allowed = to in TRANSITIONS.get(frm, ())
            assert int(res[0]) == (1 if allowed else 0), (frm, to)
            assert _states(mb, batch) == [to if allowed else frm], (frm, to)


def test_states_survive_odd_and_large_batches(mb):
    """Rows as bitmaps: neighbours are untouched, a batch not a multiple of 8 rows too."""
    batch = _put(mb, 201)
    mb.cancel(batch, list(range(0, 201, 2)))  # many rows: whole-string path
    mb.cancel(batch, [1])  # one row: BITFIELD path
    assert _states(mb, batch)[:4] == [TaskState.CANCELLED] * 3 + [TaskState.QUEUED]
    assert _counts(mb, batch) == {"cancelled": 102, "queued": 99}
    claim = _take(mb)
    assert list(claim.rows) == list(range(3, 201, 2))


def test_state_writes_runs_and_scattered_rows(mb):
    """A run of rows together and rows scattered over the whole batch (masks of a short and
    a long span) both leave every other row as it was."""
    batch = _put(mb, 3000)
    run = list(range(1000, 1100))  # 100 rows together
    scattered = list(range(5, 3000, 40))  # 75 rows over the whole batch
    assert mb.cancel(batch, run) == 100
    assert mb.cancel(batch, scattered) == len([r for r in scattered if r not in run])
    want = {r for r in run} | set(scattered)
    states = _states(mb, batch)
    assert [r for r, st in enumerate(states) if st == TaskState.CANCELLED] == sorted(want)
    claim = _take(mb)
    assert len(claim.rows) == 3000 - len(want)
    assert sorted(set(range(3000)) - set(claim.rows.tolist())) == sorted(want)


def test_attempts_count_up_then_lost(mb):
    """Attempts are a thermometer of bitmaps: each take adds one; a row at max_attempts is
    lost at its next take instead of being sent."""
    batch = _put(mb, 2)
    for k in (1, 2, 3):
        claim = _take(mb, max_attempts=3)
        assert claim is not None and list(mb.row_states(batch)[2]) == [k, k]
        mb.release([(claim.entry, batch, [0, 1])])
    assert _take(mb, max_attempts=3) is None  # out of attempts: nothing sent
    assert _states(mb, batch) == [TaskState.LOST] * 2 and mb.status(batch).finished
    assert mb.queue_length() == 0


def test_some_rows_out_of_attempts(mb):
    """Only the rows at max_attempts become lost; the others are sent."""
    batch = _put(mb, 10)
    _force_attempts(mb, batch, 3, 2)
    _force_attempts(mb, batch, 7, 2)
    claim = _take(mb, max_attempts=2)
    assert list(claim.rows) == [0, 1, 2, 4, 5, 6, 8, 9]
    states = _states(mb, batch)
    assert states[3] == states[7] == TaskState.LOST and states[0] == TaskState.SUBMITTED
    assert list(mb.row_states(batch)[2]) == [1, 1, 1, 2, 1, 1, 1, 2, 1, 1]


def test_release_entry_carries_its_rows(mb):
    """A release's new entry holds a bitmap of exactly the released rows."""
    batch = _put(mb, 10)
    claim = _take(mb)
    mb.release([(claim.entry, batch, [2, 9])])
    again = _take(mb)
    assert list(again.rows) == [2, 9] and again.n == 10
    assert _counts(mb, batch) == {"submitted": 10}


def test_padding_bits_of_a_batch_not_a_multiple_of_8(mb):
    batch = _put(mb, 10_001)
    claim = _take(mb)
    assert claim.rows is None
    assert mb.cancel(batch) == 0  # all submitted
    mb.release([(claim.entry, batch, [10_000, 5])])
    assert mb.cancel(batch, [10_000, 10_001, -1]) == 1  # out of range rows ignored
    counts = mb.status(batch).counts
    assert sum(counts.values()) == 10_001
    assert _counts(mb, batch) == {"submitted": 9_999, "queued": 1, "cancelled": 1}


def test_duplicate_row_in_a_complete_is_stored_once(mb):
    batch = _put(mb, 3)
    _take(mb)
    mb.complete([_chunk(batch, [1, 1, 0], data="x")])
    res = mb.results(batch)
    assert list(res.pos) == [1, 0, -1]  # row 1 stored once, then row 0
    assert res.result(0).data == "x" and res.result(1).data == "x" and res.result(2) is None


def test_whole_batch_take_is_fast(mb):
    """A take of a million rows is a few BITOPs (it was 1.7 s of Lua loops)."""
    from ensemble_launcher.comm.messages import TaskUpdate

    n = 1_000_000
    frames = TaskUpdate.from_tasks([_task("true")]).to_byte_array()
    batch = new_batch_id()
    # a batch of n rows without building n tasks: the move script only reads 'n'
    mb.put(frames, batch)
    mb.r.hset(mb._batch_key(batch), "n", n)
    mb.r.set(mb._batch_key(batch, ":s:queued"), b"\xff" * (n // 8))
    t0 = time.perf_counter()
    claim = _take(mb)
    took = time.perf_counter() - t0
    assert claim.rows is None and claim.n == n and _counts(mb, batch) == {"submitted": n}
    assert took < 0.2, took


def test_batch_counts_follow_every_move(mb):
    batch = _put(mb, 4)
    assert mb.status(batch).n == 4 and _counts(mb, batch) == {"queued": 4}
    claim = _take(mb)
    assert _counts(mb, batch) == {"submitted": 4}
    _finish(mb, claim, rows=[0], ack=False)
    _finish(mb, claim, ok=False, rows=[1], ack=False)
    mb.release([(claim.entry, batch, [2, 3])])
    assert _counts(mb, batch) == {"queued": 2, "done": 1, "failed": 1}
    _finish(mb, claim, rows=[0], ack=False)  # duplicate: refused, counted once
    assert _counts(mb, batch) == {"queued": 2, "done": 1, "failed": 1}
    assert sum(mb.status(batch).counts.values()) == 4


def test_move_survives_script_flush(mb):
    """The server lost the scripts (restart, SCRIPT FLUSH): the next call loads them again."""
    batch = _put(mb)
    mb.r.script_flush()
    assert _take(mb).batch == batch
    mb.r.script_flush()
    assert _states(mb, batch) == [TaskState.SUBMITTED]


def test_big_batch_is_one_entry(mb):
    tasks = [_task() for _ in range(25000)]
    batch = mb.put_tasks(tasks)
    assert mb.queue_length() == 1 and _counts(mb, batch) == {"queued": 25000}
    claim = _take(mb)
    assert claim.rows is None and claim.n == 25000
    assert claim.uids()[-1] == tasks[-1].uid
