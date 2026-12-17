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
  $ el status 3f2a9c0e...  /  el wait ...  /  el result ...  /  el ls
  ```

## 2. Pieces and data flow

```
 el submit / el run ──put (TaskUpdate frames)──▶  Mailbox  ◀──take / complete──  MailboxBridge
 el status / wait / result ◀──────read──────────  (Redis)                         └ connection ─▶ node
```

- **The mailbox** is the durable queue, kept by a server (Redis). Processes talk to it
  through a **`MailboxClient`** (package `ensemble_launcher/mailbox/`): `schema.py`
  (`TaskState`, `BatchInfo`, `BatchResults`, `Claim`, `ResultChunk`), `client/base.py` (the
  client ABC), `client/redis.py` (`RedisMailboxClient`), `server/` (section 9.1),
  `registry.py` (`mailbox_registry`, same pattern as `executors/utils.py:
  executor_registry` and `comm: transport_registry`), `bridge.py` (`MailboxBridge`).
- **`MailboxBridge`**: the only piece that talks to the cluster. It takes stored batches
  from the mailbox, sends them over one connection to a node, and writes the results back.
  The connection comes from a `ClusterClient` (`.connection`), built only to find the node
  and make it: the client is never started, and none of its buffering, futures or result
  decoding is used.
- **CLI commands** talk only to the mailbox, never to ZMQ or comm checkpoints. They start in
  milliseconds (no `ClusterClient`, no thread, no IOProcess).
- `ClusterClient` itself is unchanged for Python users (section 8); it gained read-only
  properties (`connection`, `node_id`, `req_res`, `send_retries`, `send_timeout`) for the
  bridge.

## 3. One format: the TaskUpdate, as it travels

**Nothing between `el submit` and the node encodes or decodes a task, and nothing between the
node and `el result` decodes a result.**

- **Every put is one batch**, and a batch is stored as the frames of one `TaskUpdate`
  (`TaskUpdate.from_tasks(tasks).to_byte_array()`: header, record, uids, meta, deep, deep
  offsets, deleted uids). A single `el submit` is a batch of one. The bridge sends those
  frames as they are; a node takes them like any `ClusterClient`'s.
- **The batch is the only unit; there is one id, the batch's**: `new_batch_id()`, 16 random
  bytes made by the CLI, raw inside Redis and 32 hex characters everywhere else (printed,
  typed, in the API); the Redis client converts at its boundary. **A task is `(batch, row)`**,
  its row in that TaskUpdate, which never changes. `el submit` is a batch of one, so its id
  is all a user needs; for a bigger batch the commands take `--row R`. **Nothing in Redis is
  per task** (no key per task): states, attempts and results are columns of the batch.
- Readers slice what they need out of the stored frames: `el status --tasks` reads
  `task_id`, `nnodes`, `ppn`, ... from the meta frame (153 B per row, `GETRANGE`) with numpy
  alone; `el run` / `el result` decode one task's deep record (`MailboxClient.task(batch,
  row)`) to find its output files.
- **Results** are stored as the `IResultBatch` rows they came back in (`comm/messages.py`):
  the payloads `cloudpickle.dumps((task_id, data, exception))` (`encode_result_row` /
  `decode_result_row`), appended to the batch's result columns (section 6.2). The bridge
  selects a batch's rows out of the received message (`IResultBatch.select`: column slices);
  only `el result` / `el run` unpickle them. Success is the row's state, `done` or
  `failed`.
- **Each send gets fresh uids**: the bridge replaces the uids frame (its own frame: no task is
  decoded) with random ones and maps them back to rows. A resend under the original uids
  would be dropped by a node still holding them from an earlier send (a reclaimed entry, a
  send that timed out but got through), and its result would go to the earlier sender.
- Each batch has `fmt` (`TASK_FORMAT`, from `META_DTYPE`): a bridge on an EL version with a
  different record layout fails the batch's tasks instead of misreading them.
- Cost: producers in other languages can't write tasks. That is deferred to the agents doc:
  a JSON front door that turns JSON into TaskUpdate frames at `put`.

## 4. Task lifecycle (state machine)

```
queued ──take (sent at once)──▶ submitted ──result──▶ done | failed
  ▲                               │  ▲
  │                               │  └── reclaim (sent again)
  └── release (node lost, send failed, bridge stop)
held ──deps done──▶ queued        held ──a dep failed──▶ failed
queued | held ──cancel──▶ cancelled
queued | submitted ──attempts ≥ max, at take──▶ lost       ──format mismatch, at take──▶ failed
```

- Terminal: `done`, `failed`, `cancelled`, `lost`. The batch's doorbell rings once all its
  rows are terminal.
- `attempts` counts sends; a take of a task that already had `max_attempts` (default 3)
  makes it `lost` instead of sending it, so a task that kills its node can't loop forever.
- **Take and submit are one move.** The bridge reads an entry (`XREADGROUP`), then one script
  call moves its rows `queued -> submitted` and returns the frames; the bridge sends at once.
  A cancel between the read and that move wins: the row isn't moved and isn't sent (an entry
  left with nothing to send is dropped and the next one read). Once `submitted` a task can't
  be cancelled (it is on the cluster).
- **Dependencies are per batch, on batches**: a batch is held while any batch in its `after`
  list is unfinished, and then queued (or failed) as a whole. A dependency is met when all
  its tasks are `done`, and fails as soon as one of them is failed, cancelled or lost. A
  batch failed by a dependency keeps the reason as its `error`. Its rows can still be
  cancelled one by one while held or queued.
- **The legal moves are one table**, `schema.TRANSITIONS` (from -> allowed to), and every
  move goes through one Redis script, `_MOVE`, generated from it (section 6.3). Creating a
  batch is a move from `new` (never stored).

  | from \ to | held | queued | submitted | done / failed / lost | cancelled |
  |---|---|---|---|---|---|
  | **new** | yes (deps pending) | yes | no | `failed` only (a dep failed) | no |
  | **held** | yes (no-op) | yes (deps done) | no | `failed` only (a dep failed) | yes |
  | **queued** | no | no (would queue it twice) | yes (take) | `failed` / `lost` only (refused at take) | yes |
  | **submitted** | no | yes (release) | yes (reclaim) | yes (complete, or refused at a reclaim's take) | no |
  | **terminal** | no | no | no | no | no |
- No `running` state: the cluster sends no per-task start event (gap, section 12).
- No `queued -> done`: a result that comes back for a task the bridge isn't tracking any more
  (it released it, or was wrongly counted dead) is dropped; the task runs again
  (at-least-once).

## 5. Client contract (`mailbox/client/base.py`: `MailboxClient`)

```python
@dataclass
class BatchInfo:          # what status / wait / list give
    id: str; n: int; counts: Dict[TaskState, int]
    submitted_at: float; finished_at: Optional[float]; after: List[str]
    error: Optional[str]  # why tasks failed without running (a dependency, a format mismatch)
    # .finished, .summary()

@dataclass
class BatchResults:       # some rows of a batch: states, attempts, and their result rows
    batch: str; rows, states, attempts, pos: np.ndarray
    payload: bytes; offsets: np.ndarray   # the stored result rows, as a column
    error: Optional[str]
    # .state(i), .result(i) -> Result (one made from the state when none was stored)

@dataclass(frozen=True)
class Claim:              # an entry taken by a bridge: its rows just moved to submitted
    entry: str; batch: str; frames: List[bytes]
    rows: Optional[np.ndarray]   # None: all n rows (send the frames as they are)
    n: int
    # .frames_to_send() (frames, or TaskUpdate.select(rows)), .uids()

@dataclass(frozen=True)
class ResultChunk:        # results of one batch as they came back to a bridge
    batch: str; rows: np.ndarray; states: bytes   # DONE / FAILED code per row
    payload: bytes; offsets: np.ndarray           # their result rows, as a column
    acks: List[str]       # entries with nothing left out once these are stored

class MailboxClient(ABC):
    # producers
    def put(self, frames, batch: str, after=()) -> str           # the batch id; durable on return
    def put_tasks(self, tasks, after=(), batch=None) -> str       # encode + put
    def cancel(self, batch, rows=None) -> Optional[int]           # until it is submitted
    # readers
    def status(self, batch) -> Optional[BatchInfo]
    def row_states(self, batch, rows=None) -> (rows, state codes, attempts)
    def results(self, batch, rows=None) -> Optional[BatchResults]
    def wait(self, batch, timeout=None) -> Optional[BatchInfo]    # the batch's doorbell
    def list(self, limit=100) -> List[BatchInfo]
    def task_info(self, batch, rows) -> List[dict]                # meta fields per row
    def task(self, batch, row) -> Optional[Task]
    # the bridge
    def take(self, consumer, block_s, max_attempts) -> Optional[Claim]
    def complete(self, results: [ResultChunk]) -> None             # terminal + store + ack
    def release(self, items: [(entry, batch, rows)]) -> None      # back to queued
    def heartbeat(self, consumer, ttl_s) -> bool                  # False: we were counted dead
    def reclaim(self, consumer, max_attempts) -> List[Claim]
    def close(self) -> None
```

What each method does:

| Method | Called by | Does |
|---|---|---|
| `put` | CLI | Stores one batch: the frames and its hash, and makes its tasks `queued` (one work-queue entry for all of them), or `held` if a batch in `after` is unfinished. Returns once durable. |
| `cancel` | CLI | Moves the batch's tasks (or `rows`) not on the cluster yet (`queued` / `held`) to `cancelled`: how many. |
| `status` | CLI | The batch's counts (a `BITCOUNT` per state bitmap), times, dependencies and error. Never blocks. |
| `row_states` | CLI | Per-row states and attempts, from the batch's bitmaps (a `GETRANGE` of the rows' span each). |
| `results` | CLI `run` / `result` | States plus the stored result rows: all of a batch's in three `GET`s, or a few rows by `GETRANGE`. |
| `wait` | CLI `run` / `wait` | Blocks on the batch's doorbell until every task is terminal (or `timeout`). |
| `list` | CLI `ls` | The newest batches. |
| `task_info` / `task` | CLI | A row's task fields, from its meta row; the whole `Task`, from its meta and deep rows. |
| `take` | bridge | Reads one entry for `consumer` and moves its sendable rows to `submitted` (one more attempt each), waiting up to `block_s`. Returns the frames to send. |
| `complete` | bridge | Moves rows to their terminal state, appends their result rows, acks the entries named, and settles batches whose deps are now known. One script call per 10 000 rows. |
| `release` | bridge | Gives submitted rows back without a result (node lost, send failed, bridge stopping): they go back to `queued` as a new entry, and the old entries are acked. |
| `heartbeat` | bridge, every few s | Says "this bridge is alive" for the next `ttl_s`. False if its previous beat had already expired (it was counted dead and its entries may have been taken). |
| `reclaim` | bridge, at start and periodically | Finds bridges that stopped beating and takes over their entries; the rows still out are sent again. Never takes from a live bridge, however long its tasks run. |
| `close` | all | Releases the backend's connections. Taken entries are kept, and `reclaim` finds them later. |

- Backends move opaque bytes; only the CLI's display code decodes (one row at a time).
- Sync API: the CLI is sync, and the bridge calls it from its own threads (section 7).
- Guarantee: **at-least-once**. A task may run twice if the bridge dies after sending and
  before completing. Said plainly; idempotency is the user's, or the result cache's
  (`ideas/03-result-store-and-cache.md`, `cache_key`).

## 6. Redis layout and commands per operation

One mailbox per Redis server (or per Redis database: `redis://host:6379/1` keeps clusters
that share a server apart without code). Keys have a fixed `el:` prefix (`el:q`,
`el:b:{batch}`, ...) so they don't clash with other users of that Redis; the names below
leave it out.

### 6.1 The Redis pieces used (a short primer)

Redis is a server holding named values ("keys") in memory, saved to disk (so the mailbox
survives a Redis restart when persistence is on). Each key has a type. We use six:

| Redis type | What it is | Python analogy | Commands we use |
|---|---|---|---|
| **hash** | one key holding field -> value pairs | a `dict[str, bytes]` | `HSET` write fields, `HGET` / `HMGET` / `HGETALL` read them |
| **list** | an ordered list; a reader can *block* until something is pushed | a `queue.Queue` | `LPUSH` push, `BLPOP` pop, waiting up to a timeout if empty; `BLMOVE l l` waits the same way but rotates the item in place instead of taking it (the doorbells) |
| **set** | unordered unique members | a `set[str]` | `SADD` add, `SREM` remove, `SMEMBERS` read all |
| **sorted set** | unique members, each with a number score, kept sorted by score | a `dict[str, float]` kept sorted | `ZADD` add, `ZREVRANGE` newest-first slice, `ZREMRANGEBYSCORE` drop old |
| **string** | bytes (any length) | `bytes` | `SET` / `GET`, `GETRANGE` a slice, `APPEND`, and as a bitmap `BITOP` / `BITCOUNT` (below) |
| **stream** | an append-only log of entries, each with an id assigned by Redis | a log file you append to | `XADD` append, plus the consumer-group commands below |

A **consumer group** on a stream is what makes it a work queue for several bridges:

- The group remembers which entries it has handed out. `XREADGROUP ... >` gives a reader
  ("consumer", here one per bridge) entries **no one in the group has received yet**, so
  two bridges never get the same entry.
- An entry handed out stays in the group's **pending list** (owner + time handed out) until
  the owner calls `XACK` ("done with it"). This pending list says which bridge holds which
  entry: we don't have to track it ourselves.
- `XPENDING` lists a consumer's pending entries; `XCLAIM` moves given entries to another
  consumer; `XINFO CONSUMERS` lists the group's consumers; `XGROUP DELCONSUMER` removes one.
  Together: how a live bridge takes over a *dead* bridge's tasks (section 6.3 `reclaim`).
- Not used: `XAUTOCLAIM` (take over entries unacked for N ms). It judges by how long a task
  has been out, and a long task looks the same as a dead bridge: a 1-hour task would be
  taken over and run twice while its bridge is alive.

Other tools:
- **pipeline**: send many commands in one network round trip (no atomicity). Used for speed.
- **Lua script** (`EVAL`): a small script that runs inside Redis, atomically. Used where we
  must *read and then decide* (cancel: "only if still queued"). Nothing else runs while it
  does, so a script's work must stay bounded.
- **Bitmaps**: a string read as bits; bit r is row r, counted from the most significant
  bit of byte 0 (`SETBIT` / `GETBIT` number them so; numpy `packbits` / `unpackbits` agree).
  `BITOP AND|OR|XOR dest a b ...` combines whole bitmaps into `dest`, `BITCOUNT` counts the
  set bits, both in C: about 0.2 ms for a million rows. They take keys only, never script
  values. Used for the tasks' states (one bitmap per state) and attempts.
- **`SETRANGE key off bytes`**: writes bytes at an offset (zeros before it). Used to load a
  set of rows that arrives as a bitmap of only the bytes it spans.
- **`GETRANGE key start end`**: a slice of a string. Used to read one task's uid or metadata
  record out of its batch's stored TaskUpdate frames, or one result row.
- **`APPEND key bytes`**: adds bytes to the end of a string. Used for the result columns.
- **`EXPIRE key seconds`**: Redis deletes the key after that time. Used to forget finished
  batches.

### 6.2 The keys

`{batch}` in a key is the batch's 16 **raw** id bytes (the API speaks hex). **No key is per
task**: everything a task has is a cell of its batch's columns.

| Key | Type | What it holds |
|---|---|---|
| `b:{batch}` | hash | **the batch**: `n`, `nf` (frames), `fmt`, `after_b` (the dependencies' raw batch ids, 16 bytes each), `submitted_at` (set by the creating move: the batch exists), `finished_at`, `error` (why tasks failed without running), `amax` (how many attempt bitmaps) |
| `b:{batch}:f{i}` | string | **TaskUpdate frame `i`**, as put (2: uids, 16 B per row; 3: meta, 153 B per row; 4: deep; 5: deep offsets, `int64[n+1]`). Separate strings so a reader slices one row with `GETRANGE` |
| `b:{batch}:s:{state}` | bitmap | **the tasks in that state**, one per state (`held`, `queued`, `submitted`, `done`, `failed`, `cancelled`, `lost`): bit r set = row r is in it. A row is in exactly one; none = `new` (before create). The only copy of a task's state; a state's count is its `BITCOUNT` |
| `b:{batch}:a{k}` | bitmap | the **attempts**, as a thermometer: bit r set = row r was sent at least k times (`k` = 1 .. `amax`) |
| `b:{batch}:r:f` | string | **the result rows** (payloads), appended as they come back |
| `b:{batch}:r:o` | string | their **end offsets** into `r:f`, `int64` each |
| `b:{batch}:r:r` | string | the **row** of each stored result, `int32` each, in the order stored |
| `b:{batch}:w` | list | **the batch's doorbell**: one token once every task is terminal (the only doorbell) |
| `q` | stream + group `bridges` | **the work queue**: an entry is `batch` and `rows` (`""` = all of them, else a bitmap of them, after a release) |
| `idx` | sorted set | **batch ids** by submit time, so `el ls` can show the newest |
| `held` | set | **batches waiting on dependencies**; not in `q` yet |
| `rdeps_b:{batch}` | set | the **batches waiting on a batch**. Read when its outcome is known (a task of it ended other than `done`, or all finished), to settle them |
| `bridge:{consumer}` | string with expiry | **a bridge's heartbeat**: exists while that bridge is alive |

Why frames per batch: the bridge sends what was put without touching it, and a batch of a
million tasks is one stored message, one queue entry and one send. Why columns for results:
finishing a task is a few bytes appended, with no Redis call of its own; per-task keys (a
record, a doorbell, a dependents set, as an earlier version had) cost ~6 calls per task
inside the script, and a million-task complete held Redis for seconds.

Why a bitmap per state, not a byte per row (the version before): with bytes, a move had to
look at each row in Lua -- read its byte, check the move, write it, add an attempt -- and a
take of a million rows was one 1.7 s script call. With bitmaps the rows to move are a
bitmap too (a *mask*), and a move is a few `BITOP`s over the batch, done in C, whatever the
number of rows (section 6.3). The counts are `BITCOUNT`s, so they can't drift from the
states. Attempts are a thermometer (`a1`, `a2`, ...) so that "one more attempt" and "sent
max_attempts times" are bitmap operations too.

Results come back in any order, so `r:r` says whose each one is; a reader of all
rows inverts it with numpy, a reader of one row finds it in `r:r` and slices `r:o` / `r:f`.

### 6.3 Each operation, step by step

**`_MOVE`: the one place a task's state changes**, creation, results and dependencies
included. One Lua script, on **`(batch, rows)`**, the rows as a bitmap: `''` = every row,
else the bytes the rows span and the byte they start at (Python's `_row_mask`, so ten
thousand rows together are ~1.25 KB whatever the batch's size). ARGV: `batch, to, rows,
off, acks, ttl, now, max_attempts, fmt, create, error`, then for a complete the failed rows'
bitmap and offset, the rows (int32, in the order of the results), their result rows and
their offsets. The rows' bitmap is loaded into a temporary key (`b:{B}:t:...`, `SETRANGE`):
`BITOP` takes keys only. Temporary keys are deleted before the call returns. Per call:

1. **Move (`move`).** For every state f that may move to the target t
   (`schema.TRANSITIONS`): `part = S_f AND M` -- the rows of M in f. That `AND` is the
   guard: a row in a state that can't move to t is in no part and stays. All parts are
   counted first (`BITCOUNT`), then applied: `S_f XOR part` clears them (part is inside
   S_f), `S_t OR part` sets them. For the whole batch there is no mask: `S_t OR S_f`, then
   `DEL S_f`. `from == to` (`submitted -> submitted` at a reclaim) counts as moved and
   changes nothing. A release of rows 1, 2 and 5, row 2 already done:
   ```
   M           = 0110 0100   S_submitted = 0100 0111   S_queued = 1000 1000
   part        = S_submitted AND M = 0100 0100     (rows 1, 5; row 2 stays done)
   S_submitted = S_submitted XOR part = 0000 0011
   S_queued    = S_queued OR part     = 1100 1100
   ```
2. **Attempts** (take): rows already sent `max_attempts` times are `L = M AND
   a{max_attempts}`; they move to `lost` and leave M (`M XOR L`). The rows that moved to
   `submitted` get one more: `a{k} |= a{k-1} AND moved` from the top down, then
   `a1 |= moved`.
3. **Results** (complete): the done rows are `M XOR F`, moved to `done`, F to `failed`. The
   rows that just finished get their result rows appended to `r:f`, their offsets (shifted
   by what `r:f` held, `struct.pack` in Lua) to `r:o`, their rows to `r:r`: three `APPEND`s
   per call. Usually every row finished, and all is appended as it came; otherwise (a
   duplicate, a row cancelled meanwhile) the finished bitmap is read once and only its rows
   are kept, each once -- the one loop over rows left, and only in that case.
4. **The batch**: a row failed without running keeps the reason once as `error`
   (`HSETNX`). Once the batch's outcome is known (a row ended other than `done`, or the
   terminal bitmaps' counts reach `n`) its `rdeps_b:{batch}` batches go on a work list. The
   batch finishing sets `finished_at`, rings `b:{batch}:w` and sets the expiry of every
   batch key.
5. **Dependents**, in the same call: each batch on the work list still in `held` goes
   through `check_dependencies` (its `after_b` batches' bitmap counts: one failed or gone ->
   all its held rows `failed` with `error="dependency X did not succeed"`; one unfinished ->
   stays held; else its held rows `queued` + `XADD`). A failure adds its own dependents: a
   whole cascade is one atomic call.
6. **Entries** named in `acks` are `XACK`ed + `XDEL`ed.
7. **Answer** `{nmoved, moved rows ('' if all n, else their bitmap), n}`; a take adds the
   number of frames, and the frames themselves if they total 1 MB or less. Bigger frames
   the bridge reads with plain `GET`s after the call: copying them through Lua holds Redis
   (~0.2 s per 170 MB), a plain `GET` doesn't.

| Caller | to | Notes |
|---|---|---|
| `put` (`create=1`) | `check_dependencies`: `queued` / `held` / `failed` | that state's bitmap set to every row in one `SET`; refused if the batch exists |
| `take` / `reclaim` | `submitted` | rows past `max_attempts` -> `lost`, all rows -> `failed` on a `fmt` mismatch; the others count an attempt; returns the frames. The entry is acked here only if nothing is left to send |
| `complete` | per row `done` / `failed` | appends the result rows; acks the entries with nothing left out (with the batch's last chunk) |
| `release` | `queued` | `XADD` one new entry with the moved rows; acks the old entries |
| `cancel` | `cancelled` | the batch's rows, or some; only held / queued rows move |
| a dependent batch (inside the script) | `queued` (`check_dependencies`) | |

So a duplicate `complete` is refused and the first result stays; a late `release` can't
requeue a finished task. A move is a few `BITOP`s over the batch's n/8 bytes, whatever the
number of rows (a million-row take: a few ms); a small move on a big batch pays that scan
too (~1 ms per call at 1M rows). `complete` sends one call per 10 000 rows
(`_ROWS_PER_SCRIPT`), since storing results still loops over them (offsets) in Lua. Keys other than the batch's are built
in the script: fine on one server, not Redis Cluster safe.

**Sending moves.** `_add_move(p, batch, to, rows, ...)` adds one plain `EVALSHA` to a
pipeline and `_run(build)` sends it: one round trip. Not a redis-py `Script`: in a pipeline
it sends `SCRIPT EXISTS` before every execute, a second round trip. If the server lost the
scripts (restart, `SCRIPT FLUSH`) no script in the pipeline ran (the other commands in a
pipeline are idempotent): they are loaded again and the pipeline rerun.

**`put` (el submit / submit-batch)** — each `after` id must be a batch
(`HEXISTS b:{id} submitted_at`), else `KeyError` before anything is written. Then one
pipeline:
1. `SET b:{B}:f{i}` per frame (plain commands, never script arguments, so a big deep frame
   isn't copied into Lua);
2. `HSET b:{B} n nf fmt after_b`;
3. the creating `_MOVE`, last, so no bridge can see the batch before its rows exist:
   `HSET submitted_at`, `ZADD idx`, the state's bitmap, then `held` (`SADD held`, `SADD
   rdeps_b:{dep}`), `queued` (`XADD q batch rows=""`) or `failed`.

**`take` (bridge asks for work)** — `XREADGROUP GROUP bridges {consumer} COUNT 1 BLOCK ...
STREAMS q >`, then the take `_MOVE` on that entry's rows (`XREADGROUP` blocks, so it can't
run inside a script). An entry left with nothing to send (cancelled, finished) is acked by the
move and the next one read, within `block_s`.

**`complete` (bridge got results)** — per batch per drain, one `_MOVE` per 10 000 rows with
per-row targets and result rows; the entries that are now done are acked by the batch's last
one.

**`release` (node lost, send failed, bridge stop)** — one `_MOVE` per batch, to `queued`:
one new entry with those rows (any bridge can take it), the old entries acked.

**`heartbeat` (every bridge, every `heartbeat_s`, default 10 s)**:
`SET bridge:{me} 1 PX {dead_after_s}` (default 30 s), `GET` the old value: none means our
beat had expired. A bridge that dies, hangs, or loses Redis stops refreshing it.

**`reclaim` (every bridge, at start and every `dead_after_s`)** — takes over the entries of
dead bridges only, however long tasks run:
1. `XINFO CONSUMERS q bridges`: every consumer (bridge) the group knows.
2. Pipelined `EXISTS bridge:{c}` for each. A consumer whose key is gone is dead.
3. For each dead one: `XPENDING` lists its entries, `XCLAIM` moves them to this bridge, and
   the take `_MOVE` runs on each (its rows still `submitted` are sent again, one more
   attempt; rows already finished are skipped). Then `XGROUP DELCONSUMER`.
4. Two live bridges reclaiming the same dead one at once is safe: `XCLAIM` gives each entry
   to one of them.

**`cancel` (el cancel)** — one `_MOVE` to `cancelled` on the batch's rows (all, or
`--row`s). The batch's entry may still be in `q` or read by a bridge; the take move skips
cancelled rows.

**`wait` (el wait / el run)** — the batch exists (`HGET n`), then
`BLMOVE b:{B}:w b:{B}:w RIGHT LEFT {timeout}` until it returns the token or the deadline
passes: a move from the list to itself, so it blocks while the list is empty (or the key
missing), returns at once if the bell already rang, and leaves the token (and its expiry)
for every other waiter. In chunks of at most 2 s (redis-py's socket timeout). Waiting for
some rows only (`el wait B --row R`) polls their state bytes (50 ms, backing off to 0.5 s):
the bell rings for the whole batch.

**`status` (el status)**: one pipeline: `HMGET b:{B}` (n, times, error), `HGET after_b`,
and a `BITCOUNT` per state bitmap (the counts).

**`row_states` / `results` (el status --tasks / el wait --row / el result / el run)**:
`HMGET b:{B} n submitted_at amax error` (`results` adds `GET` of `:r:r`, `:r:o` and, all
rows, `:r:f`), then one pipeline of `GETRANGE` over the rows' byte span of every state and
attempt bitmap, unpacked with numpy (a row's attempts are the sum of its bits). A few rows
read their result rows by `GETRANGE`.

**`list` (el ls)**: `ZREVRANGE idx` (newest batches), then `status` each.

### 6.4 One task's life through the keys

```
el submit "hostname"     b:B, b:B:f0..6, b:B:s:queued = 1
                         q: [e1 -> (B, all)]
bridge A take            q: e1 pending for A; b:B:s:submitted = 1 (queued: 0), b:B:a1 = 1
                         -> frames sent as they are (fresh uids frame)
  -- node lost --
bridge A release         XACK e1; q: [e2 -> (B, rows 1000 0000)]; b:B:s:queued = 1
bridge A take            q: e2 pending for A; b:B:s:submitted = 1, b:B:a2 = 1
  -- result arrives --
bridge A complete        b:B:s:done = 1; b:B:r:f += result row, :r:o += [end], :r:r += [0];
                         b:B:w = [1] (batch finished); XACK e2
el wait B                the bell rang; el result B prints the result
```

If bridge A had died instead, `e2` would stay pending for A. 30 s later `bridge:A`
expires; bridge B's next `reclaim` sees A is dead, `XCLAIM`s `e2` and sends the task again.
Had A been alive with a task running for an hour, `bridge:A` would still exist and B would
leave `e2` alone.

### 6.5 Other notes

- **Acks are ours to send, and late on purpose.** `XREADGROUP` never acks by itself: a taken
  entry stays on the bridge's pending list until `XACK`. An entry is acked when none of its
  rows is out any more (completed, released, or nothing to send). Acking on receipt would
  lose tasks if the bridge died before their results: nothing would be pending for
  `reclaim` to find.
- **`XACK` doesn't delete the entry from the stream**, only from the pending list. So every
  `XACK` is followed by `XDEL`, and `q` holds only outstanding work.
- Results are stored in the batch's result columns as they came (phase 6: payloads past a
  size cap go to files). A finished batch's keys (frames and results included) expire
  together after `result_ttl` (default 7 days); `idx` drops expired batches when `list`
  runs.
- Library: redis-py, sync client, imported lazily. Extra `mailbox = ["redis"]` in
  `pyproject.toml`.

## 7. `MailboxBridge` (`mailbox/bridge.py`)

```python
class MailboxBridge:
    def __init__(self, mailbox_client: MailboxClient, checkpoint_dir: str,
                 node_id: str = "global",
                 consumer: Optional[str] = None,      # default f"{hostname}-{pid}"
                 heartbeat_s: float = 10.0, dead_after_s: float = 30.0,
                 max_attempts: int = 3, block_s: float = 1.0, **client_kwargs): ...
    def run(self) -> None      # blocking; returns after stop()
    def stop(self, release: bool = True) -> None
```

No window, batch size or flush timer: it takes one entry and sends it, then the next.

Three threads:

1. **The caller's (`run`)**: `heartbeat()` first (so no one reclaims us), then
   `ClusterClient(checkpoint_dir, node_id, **client_kwargs).connection` (not started),
   then a loop: `heartbeat` every `heartbeat_s`, `reclaim` every `dead_after_s`, and
   `take(consumer, block_s, max_attempts)` -> send. A send:
   - frames as stored, or `TaskUpdate.select(rows)` for a subset, with a fresh uids frame
     (section 3); `{fresh uid: row}` recorded as in flight *before* sending (a result can
     beat the ACK back);
   - `conn.send(frames, key=blake2b(entry))` on the loop thread, retried `send_retries`
     times with the same key, so the node takes it once;
   - not delivered: `release`.
   While the node is known to be gone (`peer_lost`), it doesn't take: sends would only fail
   and use up attempts.
2. **The result thread**: received frames -> `Message.from_byte_array` (an `IResultBatch`:
   two struct unpacks, nothing unpickled) -> per uid its `(batch, row)` from the in-flight
   map -> per mailbox batch one `ResultChunk` (`IResultBatch.select` of its rows: column
   slices; states from `success`; the entries with nothing left out) -> one `complete` per
   drain. A uid not in flight is **dropped** (`dropped_results`): that happens only after a
   release or a false "dead", and the task runs again elsewhere. The connection's
   `peer_lost` puts a marker here: everything in flight is released.
3. **The loop thread**: one asyncio loop with the connection: `open`, a receive loop (frames
   onto the result thread's queue), the peer watcher, and the sends. No mailbox I/O on it.

- Deps (`after`) are resolved in the mailbox (section 6.3), so they survive a bridge restart
  and work across bridges.
- Counted dead (`heartbeat` returns False): forget everything in flight (results for it are
  dropped from then on) and come back as a new consumer (`{consumer}-{n}`).
- Stop (SIGTERM / `stop()`): stop taking; write the results already received; `release`
  everything still in flight (the node may finish them, but those results go to a
  connection that is gone, so they are redone); close the connection.

Where it runs:
- `el bridge --mailbox URL --checkpoint-dir DIR [--node main.m0]` — by hand.
- **Default**: `el start` with `LauncherConfig.mailbox` set spawns one bridge process per
  `bridge_node_ids` next to the launcher process, records the pids, and `el stop` stops the
  bridges first, then the launcher.
- Several bridges may share one stream (consumer group), e.g. one per sub-master
  (`main.m0`, `main.m1`): Redis balances them, and the root master isn't on the submit path.

## 8. Python users: `ClusterClient`, unchanged

- A Python program that wants futures uses `ClusterClient` directly, as today; wrapping
  the mailbox in a `ClusterClient` look-alike would add a hop and nothing else. (A Python
  producer can still `put_tasks` into the mailbox.)
- The mailbox is for producers that can't hold a connection: the CLI now, agents next.
  The `MailboxBridge` is the only Python code that uses both.

## 9. Config and discovery

```python
class MailboxConfig(BaseModel):
    backend: Literal["redis"] = "redis"
    url: Optional[str] = None                 # redis://[:password@]host:6379/0; None: EL's own
    dir: str = ".el/mailbox"                  # data dir of EL's own server (url None)
    result_ttl: float = 7 * 86400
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
Every id is a batch id (what `el submit` / `submit-batch` print); `--row R` (repeatable)
narrows a command to some tasks of a bigger batch.

| Command | Does | Exit code |
|---|---|---|
| `el submit [opts] -- CMD WORDS...` (opts: `--nnodes --ppn --ngpus --env K=V... --cwd --name --tag --executor --after ID... --stdout --stderr`) | build `Task`, `put_tasks` (a batch of one), print its id | 0; 2 on bad options |
| `el submit / run / submit-batch --call MODULE:FUNCTION [opts] -- ARGS...` | a Python function call instead of a command: `ARGS` are its arguments (`NAME=VALUE`: keyword; each value JSON if it parses, else text; `{NAME}` filled in a batch). Imported in the CLI and pickled by reference, so it must be importable on the cluster too (an installed package or a module on its `PYTHONPATH`); one that can't be pickled by name (a lambda, a nested function) is refused. `run` / `result` print its return value | 2 on a bad spec / not importable / `--stdout` given |
| `el submit -f ensemble.json` | the existing ensemble file format (the loader `EnsembleLauncher` uses), as one batch; its id | |
| `el run [same opts] [--timeout S] -- CMD WORDS...` | `put` + `wait` + print the task's stdout/stderr files, or the exception | 0 done; 1 failed / lost / cancelled; 124 timeout |
| `el submit-batch [opts] [--param NAME=V1,V2... \| NAME=linspace(a,b,n)]... [--relation many-to-many\|one-to-one] [--after ID...] -- CMD {NAME}...` | expand the ensemble (`expand_ensemble`, shared with `TaskFactory`); `{NAME}` / `{index}` filled in the command, `--cwd`, `--name`, `--stdout`, `--stderr`; one `put_tasks(..., batch=B)`; print the batch id | 0; 2 on bad params |
| `el submit-batch -f ensemble.json` | the ensemble file format, as one batch | |
| `el status ID [--row R...] [--tasks] [--json]` | `15 tasks: 2 queued, 4 submitted, 9 done` (O(1)) and the batch's error; `--tasks` / `--row` add a line per task (row, name, state, attempts, shape) | 1 if unknown |
| `el wait ID [--row R...] [--timeout S]` | block on the doorbell and print the summary; with `--row`, poll those rows and print their states | 0 all done, 1 not, 124 timeout |
| `el result ID [--row R...]` | stdout file for command tasks, else `repr(data)`; the exception if failed. More than one task: each headed `== row R: STATE ==` | 0 all done, else 1 |
| `el ls [--limit N]` | recent ids: tasks, age, states | |
| `el cancel ID [--row R...]` | cancel queued/held tasks, print `cancelled k of n` | 0; 1 if unknown, or a `--row` had started |
| `el bridge --mailbox URL --checkpoint-dir DIR [--node N]` | run a bridge in the foreground | |

- The first command word is the executable and the rest are its `args`, passed through as
  given (`run_cmd` splits only the executable string, then appends `args`). No shell:
  pipes / redirects need `bash -c 'echo a | wc -c'`, which works because the script stays
  one argument.
- `--stdout` / `--stderr` default to `{cwd}/.el/out/{batch}.{row}.{out,err}` (absolute
  paths), set on the `Task` before encoding (deep fields), so the bridge never rewrites a
  task. Shared file system assumed. `el submit`'s `--name` defaults to the id.
- A failed command's exception text carries its return code (`run_cmd` raises
  `Command failed with return code N`).
- Ctrl-C in `el run` stops waiting, prints the id, and leaves the task running.

## 11. (kept short) What the bridge never does

- Never decodes a task or a result; the only bytes it changes are the uids frame (fresh
  uids per send) and, for a subset of a batch, which rows go (`select`).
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
| Bridge cut off from Redis > `dead_after_s`, but alive | counted dead; its tasks are reclaimed and may run twice. When it reconnects and sees its key gone, it forgets its in-flight tasks (doesn't `complete` or `release` them; results that still come for them are dropped) and starts over as a new consumer |
| The bridge's node dies / restarts | the connection's `peer_lost` -> everything in flight `release`d -> sent again once the node is back |
| A send is never ACKed | retried `send_retries` times with the same key, then `release`d |
| Whole cluster stopped | bridges stop and `release`; tasks stay `queued` until a cluster + bridge comes back on the same mailbox |
| Redis down | `el submit` fails loudly; the bridge retries with backoff and keeps outcomes in its queue (bounded; past the bound they are logged and the tasks are reclaimed later) |
| Task kills its worker each time | `lost` at `max_attempts` |
| Cancel races `take` | both are `_MOVE` calls: a row is either cancelled or submitted; the take sends only the rows it moved |
| Bridge on another EL version | the batch's `fmt` doesn't match the bridge's `TASK_FORMAT` -> its tasks are `failed` with "task format mismatch" at take |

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
7. Later: `FileMailbox` (shared FS, no server: a directory per state, `rename` to claim;
   it registers no `MailboxServer`), agents (next doc). (`el mailbox`, once
   "`url="auto"`", is done: section 9.1. No `Task` objects in the bridge, once
   "`submit_encoded`", is done: batches are stored and sent as TaskUpdate frames,
   sections 3 and 7.)

## 15. Open questions

- Bridge in the launcher's process tree by default, or always separate.
- Redis on HPC: `el mailbox start` runs it where it is called; which node to call it on,
  and reaching it from login nodes (bind address vs. tunnel), is still per site.
- Large results: in Redis up to a cap, or always a path.
- Exactly-once for non-idempotent tasks: worth a protocol, or at-least-once + cache key.
- A `running` state: add a per-task start notification to the tree, or do without.
- `el run`: stream output live (tail `stdout_file`) or print at the end.
- A JSON front door for producers in other languages (agents), translated to TaskUpdate
  frames at `put`.

## 16. Implementation notes

Where the code is:

| Piece | File |
|---|---|
| States, state codes, ids, records, claims | `ensemble_launcher/mailbox/schema.py` |
| Client contract | `ensemble_launcher/mailbox/client/base.py` |
| Redis client (keys, Lua scripts) | `ensemble_launcher/mailbox/client/redis.py` |
| Backends by name / URL scheme | `ensemble_launcher/mailbox/registry.py` (`create_mailbox_client`) |
| Bridge | `ensemble_launcher/mailbox/bridge.py` |
| Running the server | `mailbox/server/base.py` (`MailboxServer`, `ServerInfo`), `mailbox/server/redis.py` |
| CLI | `ensemble_launcher/cli.py` (`submit`, `run`, `status`, `wait`, `result`, `ls`, `cancel`, `bridge`; `start` / `stop`) |
| Config | `config/config.py: MailboxConfig`, `LauncherConfig.mailbox` |
| Wire format | `messages.py: TaskUpdate` (stored and sent as is), `encode_result_row` / `decode_result_row`; `ensemble.py: TASK_FORMAT` |
| Bridge's connection | `ClusterClient.connection` (+ `node_id`, `req_res`, `send_retries`, `send_timeout`) |
| Benchmarks | `benchmarks/benchmark_mailbox_put_take.py` (put / take alone), `benchmark_mailbox_e2e.py` (`el submit-batch` -> bridge -> worker), `benchmark_mailbox.py` (ops, e2e, cli); the first two also time an old checkout put first on `PYTHONPATH` |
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
