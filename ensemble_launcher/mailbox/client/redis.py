"""Redis backend: `RedisMailboxClient`, a client of a mailbox kept on a Redis server. Layout
and the reasoning per operation: ``ideas/04-mailbox.md`` section 6.

Keys (prefix ``el:``): ``t:{id}`` task record (hash), ``q`` work queue (stream, group
``bridges``; an entry holds only the id), ``w:{id}`` doorbell (list), ``idx`` ids by submit
time (sorted set), ``held`` tasks waiting on deps (set), ``rdeps:{id}`` who waits on a task
(set), ``bridge:{consumer}`` heartbeat (string with expiry), ``b:{batch}`` a batch's size and
per-state counts (hash), ``b:{batch}:w`` the batch's doorbell (list).

**A task's state changes in one place, the `_MOVE` script**: creating it (a move from
``new``), taking, releasing, completing, cancelling it, and settling its dependents. The
legal moves are `schema.TRANSITIONS`; what entering or leaving each state also does (queue
entry, held set, dependents, doorbell, expiry, batch counts) is written once, there. Python
only builds the calls (`_add_move`) and sends them (`_run_moves`).
"""

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.schema import (
    TERMINAL,
    TRANSITIONS,
    BatchInfo,
    Claim,
    MailboxRecord,
    Outcome,
    TaskState,
    batch_task_ids,
    new_task_id,
)

_PREFIX = "el:"
_GROUP = "bridges"
_WAIT_CHUNK_S = 2.0


def _lua_set(states) -> str:
    return "{" + ", ".join(f"{s.value}=true" for s in sorted(states, key=lambda s: s.value)) + "}"


# Move one task. KEYS[1] = t:{id}. ARGV: id, to, ttl, now, entry, ret, create, then
# field, value, ... to write with the move.
#   entry:  the work-queue entry the caller holds ('' for none). Acked and deleted unless the
#           task is `claimed` or `submitted` after the call: an entry lives exactly as long
#           as a bridge holds the task.
#   ret:    comma-separated fields to return.
#   create: '1' to create the task (it must not exist yet; it moves from `new`, the fields
#           are its record, `now` its idx score).
# Answer: {1, from, ret values...} if moved (or an allowed no-op), {0, from} if refused.
# Keys other than KEYS[1] are built here from the prefix: fine on one Redis server, not
# Redis Cluster safe.
_MOVE = (
    """
local P, GROUP = '"""
    + _PREFIX
    + """', '"""
    + _GROUP
    + """'
local TERMINAL = """
    + _lua_set(TERMINAL)
    + """
local ALLOWED = {"""
    + ", ".join(f"{f.value}={_lua_set(t)}" for f, t in TRANSITIONS.items())
    + """}
local id, to, ttl, now = ARGV[1], ARGV[2], tonumber(ARGV[3]), ARGV[4]
local entry, ret, create = ARGV[5], ARGV[6], ARGV[7] == '1'
local work = {}  -- dependents to settle: tasks waiting on a task that just finished

local function task_key(i) return P .. 't:' .. i end

-- Where a task asked to be queued goes: `failed` if a dep did not succeed (or is gone),
-- `held` while one is unfinished (and the unfinished ones), else `queued`.
local function check_dependencies(key)
  local pending = {}
  for dep in string.gmatch(redis.call('HGET', key, 'after') or '', '[^,]+') do
    local s = redis.call('HGET', task_key(dep), 'state')
    if not s or (TERMINAL[s] and s ~= 'done') then
      return 'failed', 'dependency ' .. dep .. ' did not succeed'
    end
    if s ~= 'done' then table.insert(pending, dep) end
  end
  if #pending > 0 then return 'held', nil, pending end
  return 'queued'
end

-- Move task i from `from` to `to`, writing `fields` (a flat field, value list) with it.
local function move_task(i, from, to, fields)
  local key = task_key(i)
  if not ALLOWED[from] or not ALLOWED[from][to] then return false end
  if fields and #fields > 0 then redis.call('HSET', key, unpack(fields)) end
  local pending
  if to == 'queued' then
    local why
    to, why, pending = check_dependencies(key)
    if why then redis.call('HSET', key, 'success', '0', 'error', why) end
    if not ALLOWED[from][to] then return false end
  end
  if from == to then return true end

  redis.call('HSET', key, 'state', to)
  local b = redis.call('HGET', key, 'batch')
  local bk = b and (P .. 'b:' .. b)
  if bk then
    redis.call('HINCRBY', bk, from, -1)
    redis.call('HINCRBY', bk, to, 1)
  end

  if from == 'new' then redis.call('ZADD', P .. 'idx', now, i) end
  if from == 'held' then redis.call('SREM', P .. 'held', i) end
  if to == 'held' then
    redis.call('SADD', P .. 'held', i)
    for _, dep in ipairs(pending) do redis.call('SADD', P .. 'rdeps:' .. dep, i) end
  end
  if to == 'queued' then redis.call('XADD', P .. 'q', '*', 'id', i) end
  if to == 'submitted' then redis.call('HINCRBY', key, 'attempts', 1) end
  if TERMINAL[to] then
    local w = P .. 'w:' .. i
    redis.call('HSET', key, 'finished_at', now)
    redis.call('LPUSH', w, '1')
    redis.call('EXPIRE', key, ttl)
    redis.call('EXPIRE', w, ttl)
    if bk then
      local h = redis.call('HMGET', bk, 'n', 'done', 'failed', 'cancelled', 'lost')
      local fin = (tonumber(h[2]) or 0) + (tonumber(h[3]) or 0)
                + (tonumber(h[4]) or 0) + (tonumber(h[5]) or 0)
      if fin == tonumber(h[1]) then
        redis.call('LPUSH', bk .. ':w', '1')
        redis.call('EXPIRE', bk, ttl)
        redis.call('EXPIRE', bk .. ':w', ttl)
      end
    end
    local rd = P .. 'rdeps:' .. i
    for _, d in ipairs(redis.call('SMEMBERS', rd)) do table.insert(work, d) end
    redis.call('DEL', rd)
  end
  return true
end

local key = KEYS[1]
local from = redis.call('HGET', key, 'state')
local moved = false
if create then
  if not from then
    from = 'new'
    moved = move_task(id, from, to, {unpack(ARGV, 8)})
  end
elseif from then
  moved = move_task(id, from, to, {unpack(ARGV, 8)})
end

-- settle dependents (and theirs, when one fails), all in this call
while #work > 0 do
  local d = table.remove(work)
  if redis.call('HGET', task_key(d), 'state') == 'held' then move_task(d, 'held', 'queued') end
end

local held_by_bridge = {claimed=true, submitted=true}
if entry ~= '' and not held_by_bridge[redis.call('HGET', key, 'state') or ''] then
  redis.call('XACK', P .. 'q', GROUP, entry)
  redis.call('XDEL', P .. 'q', entry)
end

local out = {moved and 1 or 0, from or false}
if moved then
  for f in string.gmatch(ret, '[^,]+') do
    table.insert(out, redis.call('HGET', key, f) or false)
  end
end
return out
"""
)


def _to_str(v) -> Optional[str]:
    return None if v is None else (v.decode() if isinstance(v, bytes) else str(v))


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
        self._q = self._key("q")
        self._held = self._key("held")
        self._idx = self._key("idx")
        self._sha = self.r.script_load(_MOVE)
        try:
            # id 0: entries put before the group existed are handed out too.
            self.r.xgroup_create(self._q, _GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    # ------------------------------------------------------------------ keys

    @staticmethod
    def _key(*parts: str) -> str:
        return _PREFIX + ":".join(parts)

    def _task_key(self, id: str) -> str:
        return self._key("t", id)

    def _doorbell_key(self, id: str) -> str:
        return self._key("w", id)

    def _batch_key(self, batch: str) -> str:
        return self._key("b", batch)

    # ------------------------------------------------------------------ moves

    def _add_move(self, p, id: str, to: TaskState, *, entry: Optional[str] = None,
              ret: Sequence[str] = (), create: Optional[dict] = None,
              at: Optional[float] = None, **fields) -> None:  # fmt: skip
        """Queue one `_MOVE` on pipeline ``p``: ``id`` to ``to``, writing ``fields`` (or, with
        ``create``, creating it with that record); ``entry`` is the work-queue entry held
        for it, ``ret`` fields to return, ``at`` the time (default now)."""
        flat = [x for kv in {**(create or {}), **fields}.items() for x in kv]
        p.evalsha(self._sha, 1, self._task_key(id), id, to.value, self.result_ttl,
                  time.time() if at is None else at, entry or "", ",".join(ret),
                  int(create is not None), *flat)  # fmt: skip

    def _run_moves(self, build: Callable) -> list:
        """``build(p)`` on a pipeline, executed: one round trip. Plain ``EVALSHA`` (a redis-py
        ``Script`` in a pipeline sends ``SCRIPT EXISTS`` first, a second round trip). If the
        server lost the script (restart, ``SCRIPT FLUSH``), no move in the pipeline ran:
        load it and run the pipeline again."""
        for attempt in range(2):
            with self.r.pipeline(transaction=False) as p:
                build(p)
                try:
                    return p.execute()
                except self._redis_mod.exceptions.NoScriptError:
                    if attempt:
                        raise
                    self._sha = self.r.script_load(_MOVE)
        return []  # unreachable

    # ------------------------------------------------------------------ producers

    def put(self, tasks, after=None, ids=None, batch=None) -> List[str]:
        from ensemble_launcher.ensemble.ensemble import TASK_FORMAT

        n = len(tasks)
        after = [list(a) for a in after] if after is not None else [[] for _ in tasks]
        if len(after) != n:
            raise ValueError("after must have one list of ids per task")
        if batch is not None:
            if ids is not None:
                raise ValueError("give ids or batch, not both: a batch's ids are derived")
            ids = batch_task_ids(batch, n)
        ids = list(ids) if ids is not None else [new_task_id() for _ in tasks]
        if len(ids) != n:
            raise ValueError("ids must have one id per task")
        # Deps are tasks already in the mailbox (never tasks of this put): checked before
        # anything is written.
        deps = sorted({d for a in after for d in a})
        if deps:
            with self.r.pipeline(transaction=False) as p:
                for d in deps:
                    p.exists(self._task_key(d))
                missing = [d for d, ok in zip(deps, p.execute()) if not ok]
            if missing:
                raise KeyError(f"unknown dependency {missing[0]}")
        now = time.time()

        def build(p):
            if batch is not None:
                p.hset(self._batch_key(batch), mapping={"n": n, "new": n, "submitted_at": now})
            for i, (id, (meta, deep), deps) in enumerate(zip(ids, tasks, after)):
                at = now + i * 1e-6  # idx scores a microsecond apart keep a put's order
                rec = {"meta": meta, "deep": deep, "fmt": TASK_FORMAT, "after": ",".join(deps),
                       "attempts": 0, "submitted_at": at}  # fmt: skip
                if batch is not None:
                    rec["batch"] = batch
                self._add_move(p, id, TaskState.QUEUED, create=rec, at=at)

        res = self._run_moves(build)[-n:] if n else []
        taken = [id for id, r in zip(ids, res) if r[0] != 1]
        if taken:
            raise ValueError(f"task id {taken[0]} already exists")
        return ids

    def cancel(self, ids) -> List[bool]:
        ids = list(ids)
        res = self._run_moves(lambda p: [
            self._add_move(p, id, TaskState.CANCELLED, success=0, error="cancelled") for id in ids
        ])  # fmt: skip
        return [r[0] == 1 for r in res]

    # ------------------------------------------------------------------ readers

    _BASE_FIELDS = ("state", "attempts", "submitted_at", "finished_at", "after", "meta",
                    "success", "batch", "error")  # fmt: skip

    def _records(self, ids, with_task: bool) -> List[Optional[MailboxRecord]]:
        fields = self._BASE_FIELDS + (("deep", "result") if with_task else ())
        with self.r.pipeline(transaction=False) as p:
            for id in ids:
                p.hmget(self._task_key(id), fields)
            rows = p.execute()
        out = []
        for id, row in zip(ids, rows):
            v = dict(zip(fields, row))
            if v["state"] is None:
                out.append(None)
                continue
            succ = _to_str(v["success"])
            out.append(MailboxRecord(
                id=id,
                state=TaskState(_to_str(v["state"])),
                attempts=int(v["attempts"] or 0),
                submitted_at=float(v["submitted_at"]) if v["submitted_at"] else None,
                finished_at=float(v["finished_at"]) if v["finished_at"] else None,
                after=[a for a in (_to_str(v["after"]) or "").split(",") if a],
                meta=v["meta"],
                deep=v.get("deep"),
                success=None if succ is None else succ == "1",
                result=v.get("result"),
                batch=_to_str(v["batch"]),
                error=_to_str(v["error"]),
            ))  # fmt: skip
        return out

    def status(self, ids, with_task: bool = False):
        return self._records(list(ids), with_task)

    def _wait_for_doorbell(self, bell: str, deadline: Optional[float]) -> bool:
        """Block until doorbell ``bell`` has rung or ``deadline`` passes; whether it rang.
        The caller first checks that the task (or batch) exists: an unknown one's bell
        never rings. ``BLMOVE bell bell`` is a move from the list to itself: it blocks while
        the list is empty (or the key missing) and, once rung, rotates the token in place, so
        the token, the key and its expiry stay and every waiter sees it; a bell already rung
        returns at once. In bounded chunks: the client's socket timeout would cut an endless
        block, and a ring still wakes us at once."""
        while True:
            block = _WAIT_CHUNK_S
            if deadline is not None:
                block = min(block, deadline - time.monotonic())
                if block <= 0:
                    return False
            if self.r.blmove(bell, bell, block, "RIGHT", "LEFT") is not None:
                return True

    def wait(self, ids, timeout: Optional[float] = None):
        ids = list(ids)
        deadline = None if timeout is None else time.monotonic() + timeout
        # One round trip: does each task exist, and has its bell rung (LMOVE: the
        # non-blocking rotate)? Only tasks that exist and haven't finished are waited on.
        with self.r.pipeline(transaction=False) as p:
            for id in ids:
                p.exists(self._task_key(id))
                p.lmove(self._doorbell_key(id), self._doorbell_key(id), "RIGHT", "LEFT")
            res = p.execute()
        open_ids = [id for id, exists, rung in zip(ids, res[::2], res[1::2]) if exists and not rung]
        for id in open_ids:
            if not self._wait_for_doorbell(self._doorbell_key(id), deadline):
                break  # timed out
        return self._records(ids, with_task=True)

    def list(self, state=None, limit: int = 100) -> List[MailboxRecord]:
        out: List[MailboxRecord] = []
        start, page = 0, max(limit, 100)
        while len(out) < limit:
            ids = [_to_str(i) for i in self.r.zrevrange(self._idx, start, start + page - 1)]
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

    # ------------------------------------------------------------------ batches

    def batch_status(self, batch: str) -> Optional[BatchInfo]:
        h = {_to_str(k): _to_str(v) for k, v in self.r.hgetall(self._batch_key(batch)).items()}
        if "n" not in h:
            return None
        counts = {s: int(h.get(s.value) or 0) for s in TaskState}
        return BatchInfo(id=batch, n=int(h["n"]), counts=counts,
                         submitted_at=float(h["submitted_at"]) if h.get("submitted_at") else None)  # fmt: skip

    def wait_batch(self, batch: str, timeout: Optional[float] = None) -> Optional[BatchInfo]:
        deadline = None if timeout is None else time.monotonic() + timeout
        if self.batch_status(batch) is None:
            return None
        self._wait_for_doorbell(self._batch_key(batch) + ":w", deadline)
        return self.batch_status(batch)

    def cancel_batch(self, batch: str) -> Optional[Tuple[int, int]]:
        info = self.batch_status(batch)
        if info is None:
            return None
        done = self.cancel(batch_task_ids(batch, info.n))
        return sum(done), info.n

    # ------------------------------------------------------------------ the bridge

    def _claims(self, entries: List[Tuple[str, str]]) -> List[Claim]:
        """Claims for ``(entry, id)`` pairs this consumer now owns: each task moves to
        ``claimed`` (a reclaimed one may already be: an allowed no-op). A task that can't
        (cancelled, finished, gone) is no claim, and the script drops its entry."""
        if not entries:
            return []
        ret = ("meta", "deep", "attempts", "fmt")
        rows = self._run_moves(lambda p: [
            self._add_move(p, id, TaskState.CLAIMED, entry=entry, ret=ret) for entry, id in entries
        ])  # fmt: skip
        return [
            Claim(
                id=id,
                entry=entry,
                meta=row[2],
                deep=row[3],
                attempts=int(row[4] or 0),
                fmt=_to_str(row[5]) or "",
            )  # fmt: skip
            for (entry, id), row in zip(entries, rows)
            if row[0] == 1
        ]

    def take(self, consumer: str, n: int, block_s: float) -> List[Claim]:
        # block_s <= 0: don't block. A BLOCK that times out returns only on Redis's timer tick
        # (``hz``, 10/s by default), so even "BLOCK 1" can take 100 ms.
        block = max(1, int(block_s * 1000)) if block_s > 0 else None
        resp = self.r.xreadgroup(_GROUP, consumer, {self._q: ">"}, count=n, block=block)
        entries = []
        for _stream, items in resp or []:
            for entry, fields in items:
                if fields:
                    entries.append((_to_str(entry), _to_str(fields.get(b"id"))))
        return self._claims(entries)

    def mark_submitted(self, claims) -> List[bool]:
        # claimed -> submitted (counts an attempt). Refused for a task cancelled since it was
        # taken: the script drops its entry, and the bridge must not send it.
        res = self._run_moves(lambda p: [
            self._add_move(p, c.id, TaskState.SUBMITTED, entry=c.entry) for c in claims
        ])  # fmt: skip
        return [r[0] == 1 for r in res]

    def complete(self, outcomes: Sequence[Outcome]) -> None:
        # A duplicate result (the task is already terminal) is refused: the first stays.
        self._run_moves(lambda p: [
            self._add_move(p, o.claim.id, o.state, entry=o.claim.entry, success=int(o.success),
                       result=o.payload)  # fmt: skip
            for o in outcomes
        ])  # fmt: skip

    def release(self, claims) -> None:
        self._run_moves(lambda p: [
            self._add_move(p, c.id, TaskState.QUEUED, entry=c.entry) for c in claims
        ])  # fmt: skip

    def heartbeat(self, consumer: str, ttl_s: float) -> bool:
        old = self.r.set(self._key("bridge", consumer), 1, px=max(1, int(ttl_s * 1000)), get=True)
        return old is not None

    def reclaim(self, consumer: str) -> List[Claim]:
        consumers = [_to_str(c["name"]) for c in self.r.xinfo_consumers(self._q, _GROUP)]
        others = [c for c in consumers if c != consumer]
        if not others:
            return []
        with self.r.pipeline(transaction=False) as p:
            for c in others:
                p.exists(self._key("bridge", c))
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
                        entries.append((_to_str(entry), _to_str(fields.get(b"id"))))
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
        info: Dict = {_to_str(c["name"]): c for c in self.r.xinfo_consumers(self._q, _GROUP)}
        return int(info[consumer]["pending"]) if consumer in info else 0
