# Persistent mailbox in front of ClusterClient; el submit / el run

Status: phases 1–5 implemented (branch `mailbox`); 6–7 open (section 14). Next: agents
(separate doc).

## 1. Problem

- A `ClusterClient`'s futures live in its process (`cluster_client.py: _pending`). A CLI
  command exits, so it can't hold one.
- Results are routed to the submitting client's outbox on the node (`client_outboxes`, keyed
  by `client_id`). A new client gets a new id (`client-{hex}`) and never sees an older
  client's results. Nothing about a submission survives the client.
- `el start` keeps only a pid file (`.el_launcher.pid`) in the cwd; there is no way to reach
  a running cluster from the shell except Python.
- Wanted:
  ```
  $ el submit --ppn 4 -- python sim.py --seed 3     # prints an id, returns at once
  3f2a9c0e...
  $ el run -- hostname                               # blocks, prints output; exit 0/1
  $ el status 3f2a9c0e...  /  el wait ...  /  el result ...  /  el ls --state submitted
  ```

## 2. Pieces and data flow

```
 el submit / el run ─────────put──▶  Mailbox  ◀──take / complete──  MailboxBridge
 el status / wait / result ◀──read──  (Redis)                         └ ClusterClient ─▶ node
```

- **The mailbox** is the durable queue, kept by a server (Redis). Processes talk to it
  through a **`MailboxClient`** (new package `ensemble_launcher/mailbox/`): `schema.py`
  (`TaskState`, `MailboxRecord`, `Claim`, `Outcome`, ids), `client/base.py` (the client
  ABC), `client/redis.py` (`RedisMailboxClient`), `server/` (section 9.1),
  `registry.py` (`mailbox_registry`, same pattern as `executors/utils.py:
  executor_registry` and `comm: transport_registry`), `bridge.py` (`MailboxBridge`).
- **`MailboxBridge`**: the only piece that talks to the cluster. Owns one `ClusterClient`,
  takes from the mailbox, submits, writes results back.
- **CLI commands** talk only to the mailbox, never to ZMQ or comm checkpoints. They start in
  milliseconds (no `ClusterClient`, no thread, no IOProcess).
- `ClusterClient`'s behavior is not changed: the bridge wraps it. A client with no bridge in
  front of it works exactly as today (section 8). (Two small refactors: `_to_task` becomes
  module-level `make_task`; a give-up send raises `SendFailed`.)

## 3. One format: the task's wire record

The mailbox stores a task exactly as a `TaskUpdate` row carries it — no separate spec for
shell commands vs. callables:

- **meta**: one `META_DTYPE` record (153 B: `nnodes`, `ppn`, `ngpus_per_process`,
  `estimated_runtime`, `serialize_executable_by_value`, `task_id`, `executor_name`, `tag`),
  from `encode_meta_array([task]).tobytes()` (`ensemble/ensemble.py`).
- **deep**: `encode_deep(task)` — executable (a shell string or a callable), args, kwargs,
  env, `run_dir`, `stdout_file`, `stderr_file`, ...; cloudpickled, or the executable
  pickled by reference when `serialize_executable_by_value=False`.
- Decoding is what `TaskUpdate.task(row)` does: `meta_row_values(decode_meta_array(meta), 0)`
  -> `decode_deep(deep, by_value)` -> `build_task(uid, values, deep)`.
- Two small helpers in `ensemble.py` so neither side re-implements that:
  `encode_task(task) -> (meta: bytes, deep: bytes)` and `decode_task(uid, meta, deep) -> Task`;
  `TaskUpdate.from_tasks` / `.task` keep their column code and are unchanged.
- The CLI builds the `Task` with `make_task` (`orchestrator/cluster_client.py`, what
  `ClusterClient._to_task` uses; module-level so the CLI needs no client): the first
  command word is the executable, the rest its `args` (kept as given), and encodes it. A callable would be the same bytes, so a later producer
  (agents) needs no new format.
- No uid is stored: the bridge gives each attempt a fresh uid at `decode_task` (uids must be
  unique within a node's store, and a resend after a node loss must not collide with the
  stale one). `task_id` stays the user's name (`--name`; default the mailbox id).
- Bonus: `el status` / `el ls` read `task_id`, `nnodes`, `ppn`, ... from the meta record with
  numpy alone — nothing is unpickled to list tasks.
- **Results** use the result row format of `_ResultColumns` (`comm/messages.py`): a
  `success` byte plus the payload `cloudpickle.dumps((task_id, data, exception))`, as built
  in `from_results` and read in `to_results`. Factor those two lines into
  `encode_result_row(result) -> (success, payload)` / `decode_result_row(...)` there.
- Cost: producers in other languages can't write tasks. That is deferred to the agents doc:
  a JSON front door that turns JSON into the wire record at `put`. (`el status` / `el ls`
  cover inspection, and `state` / `attempts` / timestamps are plain strings in the hash.)
- Later optimization (not phase 1): the bridge could build the `TaskUpdate` straight from
  the stored meta/deep columns plus fresh uids (a `ClusterClient.submit_encoded`), never
  building `Task` objects. The column layout makes that a concat.

## 4. Task lifecycle (state machine)

```
queued ──take──▶ claimed ──submit ok──▶ submitted ──result──▶ done | failed
  ▲                │                       │
  └──── release ───┴── node lost / bridge stop / reclaim ──┘
queued ──cancel──▶ cancelled          submitted ──attempts ≥ max──▶ lost
held ──deps terminal──▶ queued        held ──a dep failed──▶ failed
```

- Terminal: `done`, `failed`, `cancelled`, `lost`. Only terminal states wake waiters.
- `attempts` counts submits; at `max_attempts` (default 3) a task is `lost` instead of
  requeued, so a task that kills its node can't loop forever.
- "claimed" is not a stored state: `take` moves a task straight to `submitted`, atomically
  (a Lua script, section 6.3), so `cancel` can never hit a task a bridge has already taken.
- No `running` state: the cluster sends no per-task start event (gap, section 12).

## 5. Client contract (`mailbox/client/base.py`: `MailboxClient`)

```python
@dataclass
class MailboxRecord:      # what readers get
    id: str; state: TaskState; attempts: int
    submitted_at: float; finished_at: Optional[float]; after: List[str]
    meta: bytes; deep: Optional[bytes]                 # the wire record (section 3)
    success: Optional[bool]; result: Optional[bytes]   # result row payload (section 3)
    # .info() -> the meta fields as a dict, .task() -> Task, .to_result() -> Result

@dataclass(frozen=True)
class Claim:              # a task taken by a bridge
    id: str; entry: str; meta: bytes; deep: bytes; attempts: int; fmt: str

@dataclass(frozen=True)
class Outcome:            # how a claimed task ended: DONE / FAILED / LOST + its result row
    claim: Claim; state: TaskState; success: bool; payload: bytes

class MailboxClient(ABC):
    # producers
    def put(self, tasks: Sequence[Tuple[bytes, bytes]],      # (meta, deep) per task
            after: Optional[Sequence[Sequence[str]]] = None,
            ids: Optional[Sequence[str]] = None) -> List[str]  # durable on return
    def cancel(self, ids) -> List[bool]                       # only while queued/held
    # readers
    def status(self, ids, with_task=False) -> List[Optional[MailboxRecord]]
    def wait(self, ids, timeout=None) -> List[Optional[MailboxRecord]]
    def list(self, state=None, limit=100) -> List[MailboxRecord]
    # the bridge
    def take(self, consumer: str, n: int, block_s: float) -> List[Claim]
    def mark_submitted(self, claims) -> None
    def complete(self, outcomes: Sequence[Outcome]) -> None  # terminal + wake + ack
    def release(self, claims) -> None                        # back to queued
    def heartbeat(self, consumer: str, ttl_s: float) -> bool  # False: we were counted dead
    def reclaim(self, consumer: str) -> List[Claim]
    def close(self) -> None
```

What each method does:

| Method | Called by | Does |
|---|---|---|
| `put` | CLI | Stores each task's `(meta, deep)` under a new id and makes it `queued`, or `held` if it has unfinished `after` deps. Returns the ids once the tasks are durable. |
| `cancel` | CLI | Moves tasks still `queued` / `held` to `cancelled` and wakes their waiters. Returns False for tasks already claimed or finished. |
| `status` | CLI | Returns the current record of each id (None if unknown or expired), without the `deep` blob unless `with_task`. Never blocks. |
| `wait` | CLI `run` / `wait` | Blocks until every id is terminal (or `timeout`), then returns their records, results included. |
| `list` | CLI `ls` | Returns the newest `limit` records, optionally only those in one state. |
| `take` | bridge | Claims up to `n` queued tasks for `consumer`, waiting up to `block_s` if none are queued. A claimed task belongs to that consumer until it is completed or released. |
| `mark_submitted` | bridge | Records that the claimed tasks were sent to the cluster: state `submitted`, `attempts + 1`. |
| `complete` | bridge | Stores each task's result row and terminal state (`done` / `failed` / `lost`), wakes its waiters, drops the claim, and frees `held` tasks whose deps are now finished. |
| `release` | bridge | Gives up a claim without a result (node lost, bridge stopping): the task goes back to `queued` for any bridge to take. |
| `heartbeat` | bridge, every few s | Says "this bridge is alive" for the next `ttl_s`. Returns False if its previous beat had already expired (it was counted dead and its tasks may have been taken). |
| `reclaim` | bridge, at start and periodically | Finds bridges that stopped beating and takes over their claimed tasks, so they are resubmitted. Never takes from a live bridge, however long its tasks run. |
| `close` | all | Releases the backend's connections. Claims are kept, and `reclaim` finds them later. |

- Backends move opaque bytes; only the bridge and the CLI's display code decode them.
- Sync API: the CLI is sync, and the bridge calls it from its own thread (section 7).
- Ids: `uuid4().hex` (32 hex chars; fits `STR_BYTES = 32` when used as the
  default `task_id`).
- Guarantee: **at-least-once**. A task may run twice if the bridge dies after submit and
  before complete. Said plainly; idempotency is the user's, or the result cache's
  (`ideas/03-result-store-and-cache.md`, `cache_key`).

## 6. Redis layout and commands per operation

One mailbox per Redis server (or per Redis database: `redis://host:6379/1` keeps clusters
that share a server apart without code). Keys have a fixed `el:` prefix (`el:q`,
`el:t:{id}`, ...) so they don't clash with other users of that Redis; the names below leave
it out.

### 6.1 The Redis pieces used (a short primer)

Redis is a server holding named values ("keys") in memory, saved to disk (so the mailbox
survives a Redis restart when persistence is on). Each key has a type. We use five:

| Redis type | What it is | Python analogy | Commands we use |
|---|---|---|---|
| **hash** | one key holding field -> value pairs | a `dict[str, bytes]` | `HSET` write fields, `HGET` / `HMGET` / `HGETALL` read them, `HINCRBY` add to a number field |
| **list** | an ordered list; a reader can *block* until something is pushed | a `queue.Queue` | `LPUSH` push, `BLPOP` pop, waiting up to a timeout if empty |
| **set** | unordered unique members | a `set[str]` | `SADD` add, `SREM` remove, `SMEMBERS` read all |
| **sorted set** | unique members, each with a number score, kept sorted by score | a `dict[str, float]` kept sorted | `ZADD` add, `ZREVRANGE` newest-first slice, `ZREMRANGEBYSCORE` drop old |
| **stream** | an append-only log of entries, each with an id assigned by Redis | a log file you append to | `XADD` append, plus the consumer-group commands below |

A **consumer group** on a stream is what makes it a work queue for several bridges:

- The group remembers which entries it has handed out. `XREADGROUP ... >` gives a reader
  ("consumer", here one per bridge) entries **no one in the group has received yet**, so
  two bridges never get the same entry.
- An entry handed out stays in the group's **pending list** (owner + time handed out) until
  the owner calls `XACK` ("done with it"). This pending list *is* our "claimed" state: we
  don't have to track it ourselves.
- `XPENDING` lists a consumer's pending entries; `XCLAIM` moves given entries to another
  consumer; `XINFO CONSUMERS` lists the group's consumers; `XGROUP DELCONSUMER` removes one.
  Together: how a live bridge takes over a *dead* bridge's tasks (section 6.3 `reclaim`).
- Not used: `XAUTOCLAIM` (take over entries unacked for N ms). It judges by how long a task
  has been out, and a long task looks the same as a dead bridge: a 1-hour task would be
  taken over and run twice while its bridge is alive.

Other tools:
- **`MULTI` ... `EXEC`** (a transaction): the commands between them run together, with no
  other client's command in between, and all or none are applied. Used so a crash never
  leaves a half-written task or result.
- **pipeline**: send many commands in one network round trip (no atomicity). Used for speed.
- **Lua script** (`EVAL`): a small script that runs inside Redis, atomically. Used where we
  must *read and then decide* (cancel: "only if still queued").
- **`EXPIRE key seconds`**: Redis deletes the key after that time. Used to forget old
  finished tasks.

### 6.2 The keys

| Key | Type | What it holds | Example |
|---|---|---|---|
| `t:{id}` | hash | **the task record**: everything about one task. Fields: `state` (queued / held / submitted / done / failed / cancelled / lost), `meta` and `deep` (the wire record, section 3), `after` (dep ids, comma-separated), `attempts`, `submitted_at`, `finished_at`, `success`, `result` (result row) | `t:3f2a9c0e` -> `{state: "submitted", attempts: "1", meta: <153 B>, deep: <bytes>, ...}` |
| `q` | stream + group `bridges` | **the work queue**: one entry per attempt to run a task. An entry holds only the task id; the task itself is in `t:{id}` | entry `1702-0` -> `{id: "3f2a9c0e"}` |
| `w:{id}` | list | **the doorbell** for one task: empty until the task finishes, then one token. Waiters block on it | `w:3f2a9c0e` -> `["1"]` after it finishes |
| `idx` | sorted set | **the index** of all tasks, scored by submit time, so `el ls` can show the newest | `3f2a9c0e` with score `1702123456.7` |
| `held` | set | tasks **waiting on dependencies** (`--after`); not in `q` yet | `{"7b1d4e7f"}` |
| `rdeps:{id}` | set | the **reverse dependencies** of a task: who is waiting on it. Read when it finishes, to free them | `rdeps:3f2a9c0e` -> `{"7b1d4e7f"}` |
| `bridge:{consumer}` | string with expiry | **a bridge's heartbeat**: exists while that bridge is alive. Refreshed every `heartbeat_s`, expires `dead_after_s` after the last refresh | `bridge:host3-4121` -> `"1"`, expires in 30 s |

Why the queue holds only ids: a task can go through the queue several times (node lost ->
requeued), and cancelling or reading a task must see one record. So the record lives in
`t:{id}` and the queue just says "this id needs running".

### 6.3 Each operation, step by step

**`put` (el submit)** — in one `MULTI`/`EXEC`, per task (with deps, the deps' `t:{dep}`
records are `WATCH`ed first: if one changes before `EXEC`, nothing is applied and `put`
retries, so a dep finishing mid-`put` can't leave the task stuck in `held`):
1. `HSET t:{id}` with `state=queued`, `meta`, `deep`, `attempts=0`, `submitted_at=now`.
2. `ZADD idx {now} {id}` so `el ls` finds it.
3. No deps: `XADD q * id {id}` — the task is now in the work queue.
   With deps (`--after A B`): for each dep that hasn't finished, `SADD rdeps:{dep} {id}`
   ("tell me when you finish"); then `SADD held {id}` and set `state=held` instead of
   adding to `q`. If every dep had already finished, it goes in `q` right away (or is
   `failed` if one of them failed).
4. `EXEC`: all of it is applied, or none. Return the ids.

**`take` (bridge asks for work)**
1. `XREADGROUP GROUP bridges {consumer} COUNT n BLOCK 1000 STREAMS q >`: up to `n` new
   entries, waiting up to 1 s if there are none. Redis puts them on this bridge's pending
   list.
2. One Lua script over those ids: a task still `queued` becomes `submitted` and its
   `meta`, `deep`, `attempts`, `fmt` are returned; anything else (cancelled meanwhile) gets
   nothing. Atomic with `cancel`: a task is either cancelled or claimed, never both.
3. Entries with nothing returned are `XACK`ed + `XDEL`ed and skipped. The others are
   **not** acked here (section 6.5); they are returned as claims
   `(id, stream entry id, meta, deep, attempts, fmt)`.

**`mark_submitted` (bridge sent them to the cluster)** — one pipeline of
`HINCRBY t:{id} attempts 1` per task (the state is already `submitted`). For display and
the `max_attempts` check.

**`complete` (bridge got results)** — one `MULTI`/`EXEC` per batch, per task:
1. `HSET t:{id}` `state=done|failed|lost`, `success`, `result`, `finished_at`.
2. `LPUSH w:{id} 1`: ring the doorbell; anyone in `el wait` wakes up.
3. `EXPIRE t:{id}` and `w:{id}` after `result_ttl`: forget it later.
4. `XACK q bridges {entry id}` + `XDEL q {entry id}`: off this bridge's pending list, and
   out of the stream.
Then dependencies: `SMEMBERS rdeps:{id}`; for each waiting task still `held` (a cancelled
one is skipped), if all its deps are now
finished, `SREM held` it and `XADD q` it (or mark it `failed` if a dep failed). Delete
`rdeps:{id}`. The "`SREM` and, only if it removed something, `XADD`" step is a Lua script:
two bridges finishing a task's two deps at once both see "all deps done", and only the one
whose `SREM` wins queues it, so it never runs twice.

**`release` (bridge gives a task back, e.g. node lost)** — one `MULTI`/`EXEC`:
`HSET t:{id} state queued`, `XACK` + `XDEL` the old entry, `XADD q * id {id}` (a new entry, so any
bridge can take it).

**`heartbeat` (every bridge, every `heartbeat_s`, default 10 s)**:
`SET bridge:{me} 1 EX {dead_after_s}` (default 30 s). A bridge that dies, hangs, or loses
Redis stops refreshing it, and Redis deletes the key 30 s later. It runs on the bridge's
main thread, so a stuck bridge stops beating too.

**`reclaim` (every bridge, at start and every `dead_after_s`)** — takes over the tasks of
dead bridges only, however long tasks run:
1. `XINFO CONSUMERS q bridges`: every consumer (bridge) the group knows.
2. Pipelined `EXISTS bridge:{c}` for each. A consumer whose key is gone is dead.
3. For each dead one: `XPENDING q bridges - + {n} {dead}` lists its unacked entries;
   `XCLAIM q bridges {me} 0 {entry ids...}` moves them to this bridge; the tasks are
   resubmitted. Then `XGROUP DELCONSUMER q bridges {dead}`.
4. Two live bridges reclaiming the same dead one at once is safe: `XCLAIM` gives each entry
   to one of them.
A 1-hour task on a live bridge is never touched: its bridge keeps beating. A task still
runs twice if its bridge dies while the task runs (at-least-once).

**`cancel` (el cancel)** — a Lua script, per task, so nothing can happen in between:
if `state` is `queued` or `held`, set `state=cancelled`, `SREM held {id}`,
`LPUSH w:{id} 1`, return true; otherwise return false. The task's entry may still be in
`q`; `take` drops it (step 3 there).

**`wait` (el wait / el run)**, per task:
1. `HGET t:{id} state`. Already finished: go to 4. (Checked first, so someone who starts
   waiting *after* the task finished doesn't wait forever.)
2. `BLPOP w:{id} {timeout}`: sleep in Redis until the doorbell rings (no polling). In
   chunks of at most 2 s, then back to 1: redis-py's socket timeout cuts an endless
   `BLPOP`, and a push still wakes the waiter at once.
3. `LPUSH w:{id} 1`: put the token back so other waiters on the same task wake too.
4. `HGETALL t:{id}`: return the record with its result.

**`status` (el status)**: one pipeline of `HMGET t:{id} state meta attempts submitted_at
finished_at success`. `deep` (the big field) and `result` only if asked.

**`list` (el ls)**: `ZREVRANGE idx 0 {limit-1}` (newest ids), then the same pipelined
`HMGET` as `status`.

### 6.4 One task's life through the keys

```
el submit "hostname"         t:t-1 = {state: queued}      q: [e1 -> t-1]
bridge A take                q: e1 pending for A         (t-1 still queued in the hash)
bridge A mark_submitted      t:t-1 = {state: submitted, attempts: 1}
  -- node lost --
bridge A release             XACK e1; q: [e2 -> t-1]     t:t-1 = {state: queued}
bridge A take, submit        q: e2 pending for A         t:t-1 = {submitted, attempts: 2}
  -- result arrives --
bridge A complete            t:t-1 = {state: done, result: ...}; w:t-1 = [1]; XACK e2
el wait t-1                  sees state done -> prints result
```

If bridge A had died instead of releasing, `e2` would stay pending for A. 30 s later
`bridge:A` expires; bridge B's next `reclaim` sees A is dead, `XCLAIM`s `e2` and runs the
task again. Had A been alive with a task running for an hour, `bridge:A` would still exist
and B would leave `e2` alone.

### 6.5 Other notes

- **Acks are ours to send, and late on purpose.** `XREADGROUP` never acks by itself (we
  don't use its `NOACK` option): a taken entry stays on the bridge's pending list until
  `XACK`. The bridge acks only in `complete` and `release` (plus a cancelled entry in
  `take`). Acking on receipt would lose a task if the bridge died before its result:
  nothing would be pending for `reclaim` to find.
- **`XACK` doesn't delete the entry from the stream**, only from the pending list. So every
  `XACK` is followed by `XDEL q {entry id}` in the same `MULTI`, and `q` holds only
  outstanding work instead of growing forever.

- The `deep` blob is the big field; `status` / `list` don't fetch it unless asked.
- Results are stored in the hash as they are (phase 6: payloads past a size cap go to
  `{checkpoint_dir}/mailbox/results/{id}.pkl` and the hash keeps the path). Terminal
  records expire after `result_ttl` (default 7 days); `idx` is trimmed by score when
  `list` runs.
- Each task record has `fmt` (`TASK_FORMAT`, from `META_DTYPE`): a bridge on an EL version
  with a different record layout fails the task instead of misreading it.
- Library: redis-py, sync client, imported lazily. New extra `mailbox = ["redis"]` in
  `pyproject.toml` `[project.optional-dependencies]`.

## 7. `MailboxBridge` (`mailbox/bridge.py`)

```python
class MailboxBridge:
    def __init__(self, mailbox_client: MailboxClient, checkpoint_dir: str,
                 node_id: str = "global",
                 consumer: Optional[str] = None,      # default f"{hostname}-{pid}"
                 max_inflight: int = 10000, batch: int = 1000,
                 heartbeat_s: float = 10.0, dead_after_s: float = 30.0,
                 max_attempts: int = 3, block_s: float = 1.0, **client_kwargs): ...
    def run(self) -> None      # blocking; returns after stop()
    def stop(self) -> None
```

Loop (one thread; the `ClusterClient` already has its own loop thread):

1. Start: `heartbeat()` first (so no one reclaims us), then
   `ClusterClient(checkpoint_dir, node_id, **client_kwargs).start()`, then `reclaim()` and
   resubmit what it returns (at-least-once). `heartbeat` every `heartbeat_s` and `reclaim`
   every `dead_after_s` from then on, between takes.
2. While running: if `inflight < max_inflight`, `take(consumer, min(batch, room), 1.0)`.
3. `decode_task(fresh_uid, meta, deep)` per claim, `client.submit_batch(tasks)`,
   `mark_submitted`, `fut.add_done_callback(self._on_done)`. Keeps `uid -> Claim`.
4. `_on_done` runs on the client's loop thread: it only puts `(claim, outcome)` on a
   `queue.SimpleQueue`. The bridge thread drains it, encodes the result row
   (`encode_result_row`) and calls `complete` / `release` in pipelined batches — no Redis I/O
   on the client's event loop (CLAUDE.md: don't add work or hops to `ClusterClient`'s loop).
5. Outcomes:
   - success -> `done`, result row with the data;
   - task exception -> `failed`, result row with the exception text;
   - `NodeConnectionLost` -> `release` (requeue), or `lost` at `max_attempts`;
   - `SendFailed` (`ClusterClient._send` gave up) -> same as node lost.
6. Deps (`after`) are resolved in the mailbox (section 6 `complete`), not with
   `ClusterClient`'s `dependencies=`, so they survive a bridge restart and work across
   bridges.
7. Stop (SIGTERM / `stop()`): stop taking; `release` everything in flight (the node may still
   finish them, but those results go to a client that is gone, so they are redone);
   `client.teardown()`; `mailbox.close()`.

Where it runs:
- `el bridge --mailbox URL --checkpoint-dir DIR [--node main.m0]` — by hand.
- **Default**: `el start` with `LauncherConfig.mailbox` set spawns one bridge process per
  `bridge_node_ids` next to the launcher process (`EnsembleLauncher.start`), records the
  pids, and `el stop` stops the bridges first, then the launcher.
- Several bridges may share one stream (consumer group), e.g. one per sub-master
  (`main.m0`, `main.m1`): Redis balances them, and the root master isn't on the submit path.

## 8. Python users: `ClusterClient`, unchanged

- No Python mailbox client. A Python program that wants futures uses `ClusterClient`
  directly, as today; wrapping the mailbox in a `ClusterClient` look-alike would add a hop
  and nothing else.
- The mailbox is for producers that can't hold a connection: the CLI now, agents next.
  The `MailboxBridge` is the only Python code that uses both.

## 9. Config and discovery

```python
class MailboxConfig(BaseModel):
    backend: Literal["redis"] = "redis"
    url: Optional[str] = None                 # redis://[:password@]host:6379/0; None: EL's own
    dir: str = ".el/mailbox"                  # data dir of EL's own server (url None)
    result_ttl: float = 7 * 86400
    max_inflight: int = 10000
    max_attempts: int = 3
    heartbeat_s: float = 10.0
    dead_after_s: float = 30.0
    bridge_node_ids: List[str] = ["global"]   # one bridge each

LauncherConfig.mailbox: Optional[MailboxConfig] = None   # requires cluster + checkpoint_dir
```

- `el start` writes `{checkpoint_dir}/mailbox.json` and `./.el/mailbox.json` (`backend`,
  full `url`, `checkpoint_dir`) with mode `0600`, like `{node}_secret`, since the URL may
  hold the Redis password.
- The CLI finds the mailbox, first hit wins: `--mailbox URL` -> `$EL_MAILBOX` ->
  `--checkpoint-dir` / `$EL_CHECKPOINT_DIR` -> `./.el/mailbox.json`, written by `el start` in
  its cwd (`./.el/` replaces the bare `.el_launcher.pid`: pids + mailbox pointer).
- The server: yours (`url` set) or EL's own (`url` unset, section 9.1).

### 9.1 Running the server: `el mailbox`

The mailbox outlives clusters: tasks can be queued with no cluster running, and the next
`el start` runs them. So its server has its own commands rather than living inside
`el start`:

| Command | Does |
|---|---|
| `el mailbox start [--dir D] [--backend B] [--port P] [--bind A] [--host H] [--binary X]` | starts the server (or reports the running one) and writes `./.el/mailbox.json` |
| `el mailbox stop [--dir D]` | stops it; the data stays for the next start |
| `el mailbox status [--dir D]` | up or not; tasks per state |
| `el mailbox url [--dir D]` | prints the URL, e.g. `export EL_MAILBOX=$(el mailbox url)` on another node |

- `el start` with a `MailboxConfig` without `url` uses the server in `mailbox.dir`
  (default `./.el/mailbox`), starting it first if it isn't up. `el stop` leaves it running
  and says so.
- **Backends come in pairs.** Each backend registers, under one name in
  `mailbox/registry.py`, a `MailboxClient` (`create_mailbox_client`, by URL scheme) and, if
  EL can run its server, a `MailboxServer` (`create_mailbox_server(backend, dir)`,
  `mailbox/server/base.py`: `start(**options)` idempotent, `stop()`, `status() -> ServerInfo`).
  A data dir belongs to one backend (recorded in its `server.json`). A backend whose server
  is always someone else's registers only a client.
- **Redis** (`RedisMailboxServer`, `mailbox/server/redis.py`): `redis-server` with
  `requirepass` (a random password, kept), `appendonly yes` (`appendfsync everysec`) in the
  data dir, its own session (outlives the command), and the config fed on stdin so the
  password isn't on the command line. `server.json` (0600) keeps port and password, so a
  restart gives the same URL. Binds `0.0.0.0` by default (compute nodes must reach it; the
  password guards it); the URL names this host, or `127.0.0.1` if the host name doesn't
  resolve. This host checks it over loopback.
- From a login node: `--bind` an address the compute nodes reach, or reuse the ssh tunnel
  helpers in `ensemble_launcher/mcp/utils.py`.

## 10. CLI surface (`cli.py`, typer)

| Command | Does | Exit code |
|---|---|---|
| `el submit [opts] -- CMD WORDS...` (opts: `--nnodes --ppn --ngpus --env K=V... --cwd --name --tag --executor --after ID... --stdout --stderr`) | build `Task`, `encode_task`, `put`, print id | 0; 2 on bad options |
| `el submit -f ensemble.json` | the existing ensemble file format (the loader `EnsembleLauncher` uses), one id per line | |
| `el run [same opts] [--timeout S] -- CMD WORDS...` | `put` + `wait` + print the task's stdout/stderr files, or the exception | 0 done; 1 failed / lost / cancelled; 124 timeout |
| `el status ID... [--json]` | id, task_id, state, attempts, nnodes×ppn, age (from meta) | 1 if an id is unknown |
| `el wait ID... [--timeout S]` | block until terminal | 0 if all `done`, else 1; 124 timeout |
| `el result ID` | stdout file for command tasks, else `repr(data)`; the exception if failed | 0 done, else 1 |
| `el ls [--state S] [--limit N]` | recent tasks | |
| `el cancel ID...` | cancel queued/held ones | 1 if any were past that |
| `el bridge --mailbox URL --checkpoint-dir DIR [--node N]` | run a bridge in the foreground | |

- The first command word is the executable and the rest are its `args`, passed through as
  given (`run_cmd` splits only the executable string, then appends `args`). No shell:
  pipes / redirects need `bash -c 'echo a | wc -c'`, which works because the script stays
  one argument.
- `--stdout` / `--stderr` default to `{cwd}/.el/out/{id}.{out,err}` (absolute paths), set
  on the `Task` before encoding (deep fields), so the bridge never rewrites a task. Shared
  file system assumed.
- A failed command's exception text carries its return code (`run_cmd` raises
  `Command failed with return code N`).
- Ctrl-C in `el run` stops waiting, prints the id, and leaves the task running.

## 11. (kept short) What the bridge never does

- Never edits task bytes (beyond the uid it assigns at decode).
- Never decides task outcome beyond requeue vs. `lost`: success/failure is the cluster's.

## 12. Prerequisites found in the code

- **Shell exit codes are dropped by the process pool.** `executors/utils.py: run_cmd` runs
  `subprocess.run(...)` without `check` and returns `stdout` or `None`: a non-zero exit is
  a *successful* task. Fix: raise on non-zero, with the return code in the message, as
  `AsyncMPIExecutor` already does.
- **The process pool ignores `run_dir` / `stdout_file` / `stderr_file`.** The worker passes
  them (`async_worker.py`), `AsyncMPIExecutor` honors them, `async_mp_executor.py` drops
  them in `**kwargs`. Fix: pass them to `run_cmd`. Output then works without
  `return_stdout=True` (default False) and without carrying it in results; `el run` /
  `el result` read the files.
- **The MPI executor dropped `args` of a command string** (`async_mpi_executor.py`):
  now it appends `args` and `key value` kwargs, as `run_cmd` does, so a CLI task runs the
  same on either executor.
- **No per-task start event**, so no `running` state.

## 13. Failure cases

| Failure | What happens |
|---|---|
| CLI dies after `put` | task is durable and runs |
| Bridge dies with tasks submitted | its `bridge:` key expires after `dead_after_s`; a live bridge (or the next one started) `reclaim`s its entries and resubmits (may run twice). With no bridge running, they wait in the group until one starts |
| Long task (hours) | untouched: reclaim looks at bridge liveness, not task age |
| Bridge cut off from Redis > `dead_after_s`, but alive | counted dead; its tasks are reclaimed and may run twice. When it reconnects and sees its key gone, it drops its in-flight claims (doesn't `complete` or `release` them) and starts over as a new consumer |
| The bridge's node dies / restarts | `NodeConnectionLost` -> `release` -> resubmitted after reconnect |
| Whole cluster stopped | bridges stop and `release`; tasks stay `queued` until a cluster + bridge comes back on the same mailbox |
| Redis down | `el submit` fails loudly; the bridge retries with backoff and keeps outcomes in its queue (bounded; past the bound they are logged and the tasks are reclaimed later) |
| Task kills its worker each time | `lost` at `max_attempts` |
| Cancel races `take` | Lua check-and-set; the bridge skips entries not `queued` |
| Bridge on another EL version | the record's `fmt` doesn't match the bridge's `TASK_FORMAT` -> the task is `failed` with "task format mismatch" |

## 14. Phases (1–5 done on branch `mailbox`)

1. Prereqs: shell return codes, `run_dir` / `stdout_file` handling (section 12);
   `encode_task` / `decode_task` in `ensemble.py`, `encode_result_row` /
   `decode_result_row` in `comm/messages.py` (round-trip tests for a shell task, a by-value
   callable and a by-reference callable).
2. `mailbox/` package: ABC, `RedisMailboxClient`, registry. Tests in
   `tests/test_mailbox_redis.py` against a `redis-server` started by a fixture on a free
   port (skipped if the binary is missing).
3. `MailboxBridge` + `el bridge`. Tests: a local cluster (`cluster=True`, tmp
   `checkpoint_dir`) + bridge; put N tasks, all `done`; kill the bridge mid-run, start
   another, every task reaches a terminal state (duplicates allowed); cancel while queued;
   `after` chains.
4. CLI `submit / run / status / wait / result / ls / cancel`, tested with
   `typer.testing.CliRunner`.
5. `LauncherConfig.mailbox`, `el start` spawning bridges, `mailbox.json` and `./.el/`, the
   `el stop` order. Extend `tests/test_cluster_stop.py`: no bridge process left.
6. Results spilled to files past a size cap.
7. Later: `submit_encoded` (no `Task` objects in the bridge), `FileMailbox` (shared FS, no
   server: a directory per state, `rename` to claim; it registers no `MailboxServer`),
   agents (next doc). (`el mailbox`, once "`url="auto"`", is done: section 9.1.)

## 15. Open questions

- Bridge in the launcher's process tree by default, or always separate.
- Redis on HPC: `el mailbox start` runs it where it is called; which node to call it on,
  and reaching it from login nodes (bind address vs. tunnel), is still per site.
- Large results: in Redis up to a cap, or always a path.
- Exactly-once for non-idempotent tasks: worth a protocol, or at-least-once + cache key.
- A `running` state: add a per-task start notification to the tree, or do without.
- `el run`: stream output live (tail `stdout_file`) or print at the end.
- A JSON front door for producers in other languages (agents), translated to the wire
  record at `put`.

## 16. Implementation notes

Where the code is:

| Piece | File |
|---|---|
| States, ids, records, claims | `ensemble_launcher/mailbox/schema.py` |
| Client contract | `ensemble_launcher/mailbox/client/base.py` |
| Redis client (keys, Lua scripts) | `ensemble_launcher/mailbox/client/redis.py` |
| Backends by name / URL scheme | `ensemble_launcher/mailbox/registry.py` (`create_mailbox_client`) |
| Bridge | `ensemble_launcher/mailbox/bridge.py` |
| Running the server | `mailbox/server/base.py` (`MailboxServer`, `ServerInfo`), `mailbox/server/redis.py` |
| CLI | `ensemble_launcher/cli.py` (`submit`, `run`, `status`, `wait`, `result`, `ls`, `cancel`, `bridge`; `start` / `stop`) |
| Config | `config/config.py: MailboxConfig`, `LauncherConfig.mailbox` |
| Wire helpers | `ensemble.py: encode_task` / `decode_task` / `TASK_FORMAT`; `messages.py: encode_result_row` / `decode_result_row` |
| Tests | `tests/test_mailbox_redis.py`, `test_mailbox_bridge.py`, `test_mailbox_cli.py`, `test_mailbox_server.py`; `redis_fixture.py` starts a `redis-server` (skipped without one) |

Found while building it:

- **`ClusterClient(node_id="global")` took the first entry of the checkpoint dir**, file or
  not, and didn't wait for it. With `mailbox.json` in the checkpoint dir and a bridge
  started with the cluster, it resolved to `mailbox.json`. `_resolve_node_id` now takes
  the first *directory* and waits up to `checkpoint_timeout` for one.
- **`el start` blocks while the launcher runs** (Python joins the non-daemon launcher
  process at exit). Unchanged; so the bridges it spawns are never reaped by it and turn
  into zombies once stopped. `el stop` counts a zombie as exited.
- An `el bridge` still waiting for the cluster exits on SIGTERM at once (nothing taken
  yet); a serving one stops, releases what it holds, and exits.
