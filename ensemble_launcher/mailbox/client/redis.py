"""Redis backend: `RedisMailboxClient`, a client of a mailbox kept on a Redis server. Layout and the reasoning per operation: ``ideas/04-mailbox.md``
section 6.

Keys (prefix ``el:``): ``t:{id}`` task record (hash), ``q`` work queue (stream, group
``bridges``; an entry holds only the id), ``w:{id}`` doorbell (list), ``idx`` ids by submit
time (sorted set), ``held`` tasks waiting on deps (set), ``rdeps:{id}`` who waits on a task
(set), ``bridge:{consumer}`` heartbeat (string with expiry).
"""

import time
from typing import Dict, List, Optional, Sequence, Tuple

from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.schema import (
    TERMINAL,
    Claim,
    MailboxRecord,
    Outcome,
    TaskState,
    new_task_id,
)

_PREFIX = "el:"
_GROUP = "bridges"
_WAIT_CHUNK_S = 2.0
_FAIL_STATES = (TaskState.FAILED, TaskState.CANCELLED, TaskState.LOST)

# Cancel only while queued / held, atomically with respect to `take` and `complete`.
_CANCEL = """
local s = redis.call('HGET', KEYS[1], 'state')
if s ~= 'queued' and s ~= 'held' then return 0 end
redis.call('HSET', KEYS[1], 'state', 'cancelled', 'success', '0', 'result', ARGV[2],
           'finished_at', ARGV[3])
redis.call('SREM', KEYS[2], ARGV[1])
redis.call('LPUSH', KEYS[3], '1')
redis.call('EXPIRE', KEYS[1], ARGV[4])
redis.call('EXPIRE', KEYS[3], ARGV[4])
return 1
"""

# Move a held task on once its deps are finished. Only the caller whose SREM removes it acts,
# so two bridges finishing its last two deps at once never queue it twice.
_RELEASE_HELD = """
if redis.call('SREM', KEYS[1], ARGV[1]) == 0 then return 0 end
if ARGV[2] == 'queue' then
  redis.call('HSET', KEYS[2], 'state', 'queued')
  redis.call('XADD', KEYS[3], '*', 'id', ARGV[1])
  return 1
end
redis.call('HSET', KEYS[2], 'state', 'failed', 'success', '0', 'result', ARGV[3],
           'finished_at', ARGV[4])
redis.call('LPUSH', KEYS[4], '1')
redis.call('EXPIRE', KEYS[2], ARGV[5])
redis.call('EXPIRE', KEYS[4], ARGV[5])
return 2
"""


# Claim handed-out entries: a task still queued (or submitted, when reclaimed) becomes
# submitted and its fields are returned; anything else (cancelled, finished, gone) gives false.
# Atomic with `cancel`, so a task is either cancelled or claimed, never both.
_CLAIM = """
local out = {}
for i, key in ipairs(KEYS) do
  local s = redis.call('HGET', key, 'state')
  if s == 'queued' or s == 'submitted' then
    redis.call('HSET', key, 'state', 'submitted')
    out[i] = redis.call('HMGET', key, 'meta', 'deep', 'attempts', 'fmt')
  else
    out[i] = false
  end
end
return out
"""


def _s(v) -> Optional[str]:
    return None if v is None else (v.decode() if isinstance(v, bytes) else str(v))


def _failure_row(task_id: str, message: str) -> bytes:
    from ensemble_launcher.comm.messages import Result, encode_result_row

    return encode_result_row(Result(task_id=task_id, success=False, exception=message))[1]


class RedisMailboxClient(MailboxClient):
    """A `MailboxClient` for a mailbox kept on one Redis server (or one Redis database).
    Thread-safe like redis-py's client (a connection pool)."""

    def __init__(self, url: str, result_ttl: float = 7 * 86400, **redis_kwargs):
        try:
            import redis
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "The redis mailbox needs redis-py: pip install 'ensemble_launcher[mailbox]'"
            ) from e
        self._redis_mod = redis
        self.url = url
        self.result_ttl = int(result_ttl)
        self.r = redis.Redis.from_url(url, **redis_kwargs)
        self._q = self._k("q")
        self._held = self._k("held")
        self._idx = self._k("idx")
        self._cancel = self.r.register_script(_CANCEL)
        self._release_held = self.r.register_script(_RELEASE_HELD)
        self._claim = self.r.register_script(_CLAIM)
        try:
            # id 0: entries put before the group existed are handed out too.
            self.r.xgroup_create(self._q, _GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    # ------------------------------------------------------------------ keys / helpers

    @staticmethod
    def _k(*parts: str) -> str:
        return _PREFIX + ":".join(parts)

    def _t(self, id: str) -> str:
        return self._k("t", id)

    def _w(self, id: str) -> str:
        return self._k("w", id)

    def _rdeps(self, id: str) -> str:
        return self._k("rdeps", id)

    def _settle_dependents(self, ids: Sequence[str]) -> None:
        """Queue or fail the held tasks waiting on ``ids`` (just finished), cascading through
        dependents of tasks failed here."""
        work = list(ids)
        while work:
            with self.r.pipeline(transaction=True) as p:
                for id in work:
                    p.smembers(self._rdeps(id))
                    p.delete(self._rdeps(id))
                res = p.execute()
            waiting = {_s(m) for i in range(0, len(res), 2) for m in res[i]}
            work = []
            for dep_id in waiting:
                after = (_s(self.r.hget(self._t(dep_id), "after")) or "").split(",")
                after = [a for a in after if a]
                states = [_s(s) for s in self.r.hmget(self._t(dep_id), "state")]
                if states[0] != TaskState.HELD.value:
                    continue  # cancelled meanwhile, or already moved on
                with self.r.pipeline(transaction=False) as p:
                    for a in after:
                        p.hget(self._t(a), "state")
                    dep_states = [_s(s) for s in p.execute()]
                if any(s is not None and TaskState(s) not in TERMINAL for s in dep_states):
                    continue  # still waiting on another dep
                failed = [a for a, s in zip(after, dep_states) if s != TaskState.DONE.value]
                mode = "fail" if failed else "queue"
                msg = f"dependency {failed[0]} did not succeed" if failed else ""
                r = self._release_held(
                    keys=[self._held, self._t(dep_id), self._q, self._w(dep_id)],
                    args=[
                        dep_id,
                        mode,
                        _failure_row(dep_id, msg) if failed else b"",
                        time.time(),
                        self.result_ttl,
                    ],  # fmt: skip
                )
                if r == 2:
                    work.append(dep_id)  # failed: its own dependents fail too

    # ------------------------------------------------------------------ producers

    def put(self, tasks, after=None, ids=None) -> List[str]:
        from ensemble_launcher.ensemble.ensemble import TASK_FORMAT

        after = list(after) if after is not None else [[] for _ in tasks]
        if len(after) != len(tasks):
            raise ValueError("after must have one list of ids per task")
        ids = list(ids) if ids is not None else [new_task_id() for _ in tasks]
        if len(ids) != len(tasks):
            raise ValueError("ids must have one id per task")
        now = time.time()
        # One idx score per task, a microsecond apart, so `list` keeps a batch in put order
        # (ids are random, so they can't break ties).
        score = [now + i * 1e-6 for i in range(len(tasks))]

        def record(id, meta, deep, deps, state):
            return {"state": state, "meta": meta, "deep": deep, "fmt": TASK_FORMAT,
                    "after": ",".join(deps), "attempts": 0, "submitted_at": now}  # fmt: skip

        plain = [i for i, d in enumerate(after) if not d]
        if plain:
            with self.r.pipeline(transaction=True) as p:
                for i in plain:
                    meta, deep = tasks[i]
                    p.hset(self._t(ids[i]), mapping=record(ids[i], meta, deep, [], "queued"))
                    p.zadd(self._idx, {ids[i]: score[i]})
                    p.xadd(self._q, {"id": ids[i]})
                p.execute()
        for i, deps in enumerate(after):
            if deps:
                self._put_with_deps(ids[i], *tasks[i], list(deps), record, now, score[i])
        return ids

    def _put_with_deps(self, id, meta, deep, deps, record, now, score) -> None:
        watch = [self._t(d) for d in deps]
        with self.r.pipeline(transaction=True) as p:
            while True:
                try:
                    p.watch(*watch)
                    states = [_s(p.hget(k, "state")) for k in watch]
                    unknown = [d for d, s in zip(deps, states) if s is None]
                    if unknown:
                        raise KeyError(f"unknown dependency {unknown[0]}")
                    bad = [d for d, s in zip(deps, states) if TaskState(s) in _FAIL_STATES]
                    pending = [d for d, s in zip(deps, states) if TaskState(s) not in TERMINAL]
                    p.multi()
                    p.zadd(self._idx, {id: score})
                    if bad:
                        rec = record(id, meta, deep, deps, "failed")
                        rec.update(success=0, finished_at=now,
                                   result=_failure_row(id, f"dependency {bad[0]} did not succeed"))  # fmt: skip
                        p.hset(self._t(id), mapping=rec)
                        p.lpush(self._w(id), 1)
                        p.expire(self._t(id), self.result_ttl)
                        p.expire(self._w(id), self.result_ttl)
                    elif pending:
                        p.hset(self._t(id), mapping=record(id, meta, deep, deps, "held"))
                        p.sadd(self._held, id)
                        for d in pending:
                            p.sadd(self._rdeps(d), id)
                    else:
                        p.hset(self._t(id), mapping=record(id, meta, deep, deps, "queued"))
                        p.xadd(self._q, {"id": id})
                    p.execute()
                    return
                except self._redis_mod.WatchError:
                    continue  # a dep changed state meanwhile: decide again

    def cancel(self, ids) -> List[bool]:
        out, cancelled = [], []
        for id in ids:
            ok = bool(self._cancel(
                keys=[self._t(id), self._held, self._w(id)],
                args=[id, _failure_row(id, "cancelled"), time.time(), self.result_ttl],
            ))  # fmt: skip
            out.append(ok)
            if ok:
                cancelled.append(id)
        if cancelled:
            self._settle_dependents(cancelled)
        return out

    # ------------------------------------------------------------------ readers

    _BASE_FIELDS = ("state", "attempts", "submitted_at", "finished_at", "after", "meta",
                    "success")  # fmt: skip

    def _records(self, ids, with_task: bool) -> List[Optional[MailboxRecord]]:
        fields = self._BASE_FIELDS + (("deep", "result") if with_task else ())
        with self.r.pipeline(transaction=False) as p:
            for id in ids:
                p.hmget(self._t(id), fields)
            rows = p.execute()
        out = []
        for id, row in zip(ids, rows):
            v = dict(zip(fields, row))
            if v["state"] is None:
                out.append(None)
                continue
            succ = _s(v["success"])
            out.append(MailboxRecord(
                id=id,
                state=TaskState(_s(v["state"])),
                attempts=int(v["attempts"] or 0),
                submitted_at=float(v["submitted_at"]) if v["submitted_at"] else None,
                finished_at=float(v["finished_at"]) if v["finished_at"] else None,
                after=[a for a in (_s(v["after"]) or "").split(",") if a],
                meta=v["meta"],
                deep=v.get("deep"),
                success=None if succ is None else succ == "1",
                result=v.get("result"),
            ))  # fmt: skip
        return out

    def status(self, ids, with_task: bool = False):
        return self._records(list(ids), with_task)

    def wait(self, ids, timeout: Optional[float] = None):
        deadline = None if timeout is None else time.monotonic() + timeout
        for id in ids:
            while True:
                state = _s(self.r.hget(self._t(id), "state"))
                if state is None or TaskState(state) in TERMINAL:
                    break
                # Block in bounded chunks: the client's socket timeout would cut an endless
                # BLPOP. A push still wakes us at once; between chunks the state is re-read.
                block = _WAIT_CHUNK_S
                if deadline is not None:
                    block = min(block, deadline - time.monotonic())
                    if block <= 0:
                        break
                if self.r.blpop([self._w(id)], timeout=block) is not None:
                    self.r.lpush(self._w(id), 1)  # put it back: other waiters wake too
            if deadline is not None and time.monotonic() >= deadline:
                break
        return self._records(list(ids), with_task=True)

    def list(self, state=None, limit: int = 100) -> List[MailboxRecord]:
        out: List[MailboxRecord] = []
        start, page = 0, max(limit, 100)
        while len(out) < limit:
            ids = [_s(i) for i in self.r.zrevrange(self._idx, start, start + page - 1)]
            if not ids:
                break
            start += page
            recs = self._records(ids, with_task=False)
            gone = [i for i, r in zip(ids, recs) if r is None]
            if gone:
                self.r.zrem(self._idx, *gone)  # expired records
                start -= len(gone)
            out.extend(r for r in recs if r is not None and (state is None or r.state == state))
        return out[:limit]

    # ------------------------------------------------------------------ the bridge

    def _claims(self, entries: List[Tuple[str, str]]) -> List[Claim]:
        """Claims for ``(entry, id)`` pairs this consumer now owns; entries whose task is no
        longer runnable (cancelled, gone, finished) are acked and dropped."""
        if not entries:
            return []
        rows = self._claim(keys=[self._t(id) for _, id in entries])
        claims, stale = [], []
        for (entry, id), row in zip(entries, rows):
            if not row:
                stale.append(entry)
                continue
            meta, deep, attempts, fmt = row
            claims.append(Claim(id=id, entry=entry, meta=meta, deep=deep,
                                attempts=int(attempts or 0), fmt=_s(fmt) or ""))  # fmt: skip
        if stale:
            with self.r.pipeline(transaction=True) as p:
                p.xack(self._q, _GROUP, *stale)
                p.xdel(self._q, *stale)
                p.execute()
        return claims

    def take(self, consumer: str, n: int, block_s: float) -> List[Claim]:
        # block_s <= 0: don't block. A BLOCK that times out returns only on Redis's timer tick
        # (``hz``, 10/s by default), so even "BLOCK 1" can take 100 ms.
        block = max(1, int(block_s * 1000)) if block_s > 0 else None
        resp = self.r.xreadgroup(_GROUP, consumer, {self._q: ">"}, count=n, block=block)
        entries = []
        for _stream, items in resp or []:
            for entry, fields in items:
                if fields:
                    entries.append((_s(entry), _s(fields.get(b"id"))))
        return self._claims(entries)

    def mark_submitted(self, claims) -> None:
        if not claims:
            return
        with self.r.pipeline(transaction=False) as p:
            for c in claims:
                p.hincrby(self._t(c.id), "attempts", 1)
            p.execute()

    def complete(self, outcomes: Sequence[Outcome]) -> None:
        if not outcomes:
            return
        now = time.time()
        with self.r.pipeline(transaction=True) as p:
            for o in outcomes:
                t, w = self._t(o.claim.id), self._w(o.claim.id)
                p.hset(t, mapping={"state": o.state.value, "success": int(o.success),
                                   "result": o.payload, "finished_at": now})  # fmt: skip
                p.lpush(w, 1)
                p.expire(t, self.result_ttl)
                p.expire(w, self.result_ttl)
                p.xack(self._q, _GROUP, o.claim.entry)
                p.xdel(self._q, o.claim.entry)
            p.execute()
        self._settle_dependents([o.claim.id for o in outcomes])

    def release(self, claims) -> None:
        if not claims:
            return
        with self.r.pipeline(transaction=True) as p:
            for c in claims:
                p.hset(self._t(c.id), "state", TaskState.QUEUED.value)
                p.xack(self._q, _GROUP, c.entry)
                p.xdel(self._q, c.entry)
                p.xadd(self._q, {"id": c.id})
            p.execute()

    def heartbeat(self, consumer: str, ttl_s: float) -> bool:
        old = self.r.set(self._k("bridge", consumer), 1, px=max(1, int(ttl_s * 1000)), get=True)
        return old is not None

    def reclaim(self, consumer: str) -> List[Claim]:
        consumers = [_s(c["name"]) for c in self.r.xinfo_consumers(self._q, _GROUP)]
        others = [c for c in consumers if c != consumer]
        if not others:
            return []
        with self.r.pipeline(transaction=False) as p:
            for c in others:
                p.exists(self._k("bridge", c))
            alive = p.execute()
        entries: List[Tuple[str, str]] = []
        for c, is_alive in zip(others, alive):
            if is_alive:
                continue
            while True:
                pending = self.r.xpending_range(self._q, _GROUP, min="-", max="+", count=1000,
                                                consumername=c)  # fmt: skip
                if not pending:
                    break
                got = self.r.xclaim(self._q, _GROUP, consumer, min_idle_time=0,
                                    message_ids=[x["message_id"] for x in pending])  # fmt: skip
                for entry, fields in got:
                    if fields:
                        entries.append((_s(entry), _s(fields.get(b"id"))))
                    else:  # entry deleted from the stream: nothing to run
                        self.r.xack(self._q, _GROUP, entry)
            self.r.xgroup_delconsumer(self._q, _GROUP, c)
        return self._claims(entries)

    def close(self) -> None:
        self.r.close()

    # ------------------------------------------------------------------ for tests / tools

    def queue_length(self) -> int:
        return self.r.xlen(self._q)

    def pending_of(self, consumer: str) -> int:
        info: Dict = {_s(c["name"]): c for c in self.r.xinfo_consumers(self._q, _GROUP)}
        return int(info[consumer]["pending"]) if consumer in info else 0
