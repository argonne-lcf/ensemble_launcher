# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Install & Setup

```bash
# Editable install with dev dependencies
python3 -m pip install -e ".[dev]"

# Optional extras
python3 -m pip install -e ".[mcp]"       # mcp + paramiko
python3 -m pip install -e ".[dragonhpc]" # DragonHPC backend
```

The CLI entry point is `el` (`ensemble_launcher/cli.py`): `start` / `stop` / `profile`, and
the mailbox commands (see "Mailbox and the task CLI").

Pre-commit (`.pre-commit-config.yaml`) runs `ruff check --fix` and `ruff format` (line length
100, settings in `pyproject.toml`) plus whitespace / end-of-file fixes. Run `pre-commit install`
once per clone; `pre-commit run --all-files` checks everything. CI runs the same hooks as the
first job of `.github/workflows/tests.yml`; the tests start only if it passes. Package `__init__.py` files list their re-exports in
`__all__` (else ruff flags them as unused imports).

## Running Tests

Tests live in `ensemble_launcher/tests/`. They must be run from that directory because several tests import from `utils.py` via a relative import:

```bash
cd ensemble_launcher/tests
pytest                                   # all tests
pytest test_ensemble_launcher.py         # end-to-end launcher tests
pytest test_async_master.py              # async master/worker tests
pytest test_cluster.py                   # cluster-mode tests
pytest test_mcp.py                       # MCP interface tests
pytest test_ensemble_launcher.py::test_el_run  # single test
```

Tests require `pytest-asyncio` (already in `install_requires`). Async tests are decorated with `@pytest.mark.asyncio`.

`conftest.py` forces the `spawn` start method, so a spawned orchestrator node does **not**
import the test module that launched it. A policy registered with `@policy_registry.register`
inside a test file is therefore invisible to the node. Put fixture policies in a separate
module (see `tests/policy_fixtures.py`) and point the child at it with
`EL_EXTERNAL_POLICY_PATH` / `EL_EXTERNAL_POLICY_MODULE`.

Default scratch directories clean up after themselves: `AsyncMPIExecutor`'s
`.mpi_tmp_<uuid>` is removed on `shutdown` / `ashutdown` (directories you pass in are
kept). A killed run still leaves them. `task-N/` from
`test_async_worker.py`'s working-directory test is never cleaned up. The `task-N/` ones contain a *copy of the test file*, so an
interrupted run breaks the next collection with `import file mismatch`. Clear them with
`rm -rf task-[0-9]*` before re-running.

## Architecture Overview

### Core abstraction layers (bottom-up)

1. **Executors** (`ensemble_launcher/executors/`) — launch subprocesses or coroutines. Registry pattern: `executor_registry.create_executor(name)`. Key executors:
   - `async_processpool` — `AsyncProcessPoolExecutor` (default for serial tasks)
   - `async_mpi` — `AsyncMPIExecutor` (MPI tasks)
   - `async_threadpool`, `async_loky`, `async_pinned`, `async_mpi_processpool` (runs `executors/mpi_pool.py`)

2. **Communication** (`ensemble_launcher/comm/`) — message passing between nodes.
   `AsyncComm` (`comm/async_base.py`) is the node's comm (its transport is chosen by name,
   `zmq` or `mp`). Below it, `comm/pipe/` holds the connection layer that both the
   comm layer and the standalone endpoints (actors, policy) build on: the shared bases at the
   top (`async_connection.py` front ends, `io_process.py` IOProcess + queues,
   `async_transport.py`, `registry.py`), and one subpackage per transport, each with
   `connection.py` / `io_process.py` / `transport.py` -- `comm/pipe/zmq/`
   (`AsyncZMQRouterConnection` / `AsyncZMQDealerConnection`, `ZMQRouterIOProcess` /
   `ZMQDealerIOProcess`, `AsyncZMQTransport`) and `comm/pipe/mp/` (multiprocessing.Pipe).
   **Connections are a front end plus an `IOProcess`, joined by one two-way queue.**
   `AsyncConnection` (and `ServerConnection` / `ClientConnection`, the ZMQ router/dealer and MP
   classes) is only the API: each side holds one end of the queue (`put_nowait` reaches the
   other end's `get`); `send(..., key=None)` puts `("send", req_id, target, timeout, key, frames)` and awaits
   `("sent", req_id, ok)`; `recv` reads `("data", frames)` the IOProcess put; `add/remove_expected_remote` and `set_unknown_sender_validator`
   become `("control", ...)` items. **All ACK handling lives in the `IOProcess`**
   (`comm/pipe/io_process.py`; the per-transport subclasses in `zmq/io_process.py` /
   `mp/io_process.py` hold the socket code): its receive loop verifies the sender (the rules live on the front end and reach the
   IOProcess at construction or as control items; only with `req_res`), ACKs at once and
   forwards; its sends wait for the peer's ACK with the timeout. **Wire msg ids are 16
   bytes**: the send's `key`, or random. A resend passes the same key (comm passes
   `msg.message_id`), and the receiving IOProcess remembers `(sender, msg id)` (LRU, 10 000):
   a resend is ACKed again but not forwarded. That is the only duplicate check. The IOProcess runs on the
   caller's loop (`LocalIOQueue.pair()`: two cross-wired `asyncio.Queue`s), or with
   `io_process=True` + `req_res=True` on a ZMQ connection, in its own spawned process
   (`SocketIOQueue(send_path, recv_path, bind)` on each side: one Unix stream socket per path,
   items length-framed and parsed in a `BufferedProtocol`; the IOProcess gets the owner's two
   paths reversed; built from the paths alone, then `await open()` / `await close()`;
   `start_io_process` is a coroutine too. The bind side's `open()` only listens -- the owner
   opens before it spawns the IOProcess -- and items put before the peer connects are kept and
   sent in order. `ZMQIOQueue` has the same interface, kept for `benchmark_io_queue.py`).
   **Fast path:** every queue takes `routes={kind: asyncio.Queue}`; received items of a routed
   kind land in that queue already decoded and never reach `get()` (`SocketIOQueue` routes in
   `buffer_updated` by the kind frame, `LocalIOQueue` on the peer's put, `ZMQIOQueue` inside
   `get()`). The front end routes `"data"` to the queue given to `open(routes=...)`, by default its
   own `_msg_queue` (`recv()` returns `item[1]`; a connection opened with a route is not read
   with `recv()`), so
   `_listen` only sees `"sent"` / `"ready"` and IOProcess death; the IOProcess routes `"send"`
   to `IOProcess.send_requests` (its `_send_loop`), so `_input_loop` only sees `"control"`), so
   a busy event loop can't delay ACKs -- the 2048-node failure in #69. `LauncherConfig.comm_io_process`
   turns that on for every node's data transport (heartbeats, `PolicyEndpoint`, clients and
   actors stay in process); it is carried in the transport and connection states, so a child's
   parent connection runs out of process in the child too. Out of process the unknown-sender
   validator must be a `SenderRule` (prefix + secret), not a closure. The IOProcess exits when
   its owner dies. Tests: `EL_TEST_COMM_IO_PROCESS=1 pytest -m core` runs the suite with it on.
   **Peer liveness is an optional IOProcess capability**, since not every transport can tell
   that its peer is gone (that's why nodes use `HeartBeatProcess`). A transport that can sets
   `IOProcess.provides_peer_liveness` and implements `_raw_watch_peer`, calling `_peer_up()` /
   `_peer_down()`; the IOProcess reports each change as `("peer", alive)`, and the front end
   turns it into its `peer_connected` / `peer_lost` events (`conn.peer_liveness` says whether
   they can ever change; an IOProcess dying also sets `peer_lost`). Today only the
   non-lightweight `ZMQDealerIOProcess` provides it: a socket monitor on the ZMTP heartbeat
   (5 s / 15 s, run by libzmq's threads, so a busy loop can't cause a false alarm). The watcher
   is cancelled before the socket closes, so our own close is never reported. `AsyncComm` does
   not use it yet; `ClusterClient` does.
   Messages are typed dataclasses in `comm/messages.py`: `Message`, `Status`,
   `ResultBatch`, `IResultBatch`, `TaskUpdate`, `NodeUpdate`, `Stop`, `Done`, `TaskRequest`,
   `NodeRequest`. (Heartbeats are not a message type — they live in `comm/hb.py` as
   `HeartBeatProcess`.) **One wire format, nothing pickled on receipt:** frames are
   `[header "!H16s" (type id, 16-byte message_id), record (the class's `_RECORD` struct of
   scalar fields; strings fixed width, 32 B), *_COLUMNS, *_OBJECTS]`. Decoding is two struct
   unpacks and attaching frames. `_OBJECTS` (`NodeUpdate.nodes`, `TaskRequest.free_resources`)
   are pickled, rare messages only; result payloads stay cloudpickled per row and are decoded
   only by `to_results()`. Messages carry no `sender` / `receiver` / `timestamp` (the
   identity frame says who sent it). `Result` is not a message: it is what `to_results()`
   builds. A transport that pickles frames (the MP pipe) must turn zero-copy `memoryview`
   columns into bytes first.

3. **Scheduler** (`ensemble_launcher/scheduler/`) — assigns tasks to worker nodes.
   The live async path is `AsyncChildrenScheduler` / `AsyncTaskScheduler`
   (`scheduler/async_scheduler.py`), on the `Scheduler` base (`scheduler/scheduler.py`).
   Two policy families, registered in separate namespaces by
   `policy_registry.register(name, type="policy"|"children_policy")`:
   - task policies (`Policy.get_score`) — `fifo_policy` (default), `large_resource_policy`
   - children policies (`ChildrenPolicy`) — `simple_split_children_policy` (default),
     `bin_packing_children_policy`, `fixed_leafs_children_policy`

   **Uids between nodes, handles inside one.** Every `Task` has an internal 16-byte `uid` (set
   at creation; `task_id` is only the user's name and need not be unique). The uid is how
   *nodes* (and `ClusterClient`) name a task to each other: it travels in every `TaskUpdate`
   and result, and `ClusterClient` futures key by it. **Inside a node everything uses the
   store's handle** (an opaque int64, see Task store): schedulers, policies, outboxes,
   `unplaced`, the worker's pending/running state and futures. Uids become handles in one
   place, `store.lookup` (results arriving, `deleted_uids`); handles become uids only when the
   store builds a message (`build_update`, `build_failed_results`) or a `Task`. Never send or
   checkpoint a handle. `TaskUpdate` / `ResultBatch` / `IResultBatch` carry items as columns
   (`comm/blob.py`: fixed-width `uids` plus blob + `int64` offsets) and are built with
   `TaskUpdate.from_tasks` / `ResultBatch.from_results`; masters split and join them with
   `select` / `concat` and never decode them. Only workers build `Task`s (`store.task(h)`,
   right before submitting) and only the root / `ClusterClient` build `Result`s
   (`.to_results()`, `.data`). Do not reintroduce per-task Python objects on masters: that was
   #65 (GC at 38% of `main`'s busy time at 256 nodes). Measure with
   `benchmarks/benchmark_master_routing.py` (`--hold` keeps tasks held).

   **Task store.** `self.tasks` on both schedulers is a `TaskStore` (`taskstore/base.py` has
   the contract), chosen by `LauncherConfig.task_store`. It holds every per-task fact a node
   has: the bytes, plus two int32 columns -- **assignment** (`UNASSIGNED` = a master's pool,
   or a tag >= 0: the wid of the child the task is placed on) and **client** (`NO_CLIENT` =
   from the parent, else a code for the submitting client; `client_name(code)`). A **handle**
   is unique among live tasks, stable until `release`, increasing within one `add`, and
   opaque (`SegmentTaskStore` uses `seg << 32 | row`, so a handle finds its row with no
   lookup; another store could use a row counter or a `rowid`). The Mapping side is keyed by
   handle: policies get the store via `bind_tasks` and read `self.tasks[h]` (a `TaskMeta`,
   decoded on demand -- don't keep them). Batch ops take handle arrays: `assign(idx, tag)`
   (only rows still `UNASSIGNED`), `assigned(idx)` (`RELEASED` for gone ones),
   `assigned_to(tag)`, `reassign(from, to)`, `count(tag)`, `groups()`, `clients(idx)`,
   `meta_columns`, `build_update`, `build_failed_results`, `mark_delivered`, `release`.
   `SegmentTaskStore` keeps received updates as segments, offloads past
   `task_store_hot_bytes` to `task_store_dir` (mmap; the assignment/client/delivered columns
   stay in memory on the segment), and `release` drops finished tasks at once -- so
   `h in store` means "still to run". The store forgets finished tasks, so
   `len(scheduler.tasks)` shrinks; use `scheduler.state.ntasks_added` for totals. It keeps
   **no task status**: how a task ended travels in its result, and workers only count
   outcomes (`state.ncompleted` / `nfailed`). On masters, `queue_result` -> `lookup` ->
   `clients(idx)` (only if `has_clients()`) -> `release` is the whole result path, and the
   batch goes up untouched when no task has a client. `taskstore` must not import
   `comm.messages` at module level (circular import via `scheduler.resource`).

   **Task meta is a fixed-width record** (`ensemble.META_DTYPE`, 153 B: numeric fields plus
   `task_id` / `executor_name` / `tag` as 32-byte ASCII, truncated with a warning; empty
   means `None`). `TaskUpdate._meta` is a structured array (`np.frombuffer` on receipt).
   Reading it per row is *slower* than the old pickled tuple (a numpy field read is ~300 ns),
   so hot paths read **columns**: `store.meta_columns(idx)` returns one array aligned with
   `idx` (any order; gathered once per segment, then reordered). Policies get it through
   the optional column entry points `get_children_tasks_columns` /
   `get_children_resources_columns` (children) and `get_scores_columns` (task);
   `get_children_tasks_columns` returns **one wid per row** (-1: unplaced) rather than
   per-child lists (the default bridges to the row method via `wids_from_groups`). The
   scheduler calls whichever of a row/column pair is defined furthest down the policy's MRO
   (`policy.prefers_columns`), so row-only plugged-in policies keep working and a subclass
   overriding a row method is not bypassed. The built-ins (`SimpleSplit` -- round robin per
   shape, `BinPacking`, `LargeResourcePolicy`) are vectorized. `TaskMeta` / `build_task`
   decode one row to Python values with `meta_row_values` -- never hand numpy scalars or
   bytes to `Task`.

   **Master scheduler state.** `scheduler.state` is a `SchedulerState` (`scheduler/state.py`)
   and holds **only the children's state and resource allocations**: `children` (one `Child`
   record each -- `wid`, `job_resource`, `state`, `status`, `allocated`, `ready`/`done`
   events, `outbox`), `wid_counter`, `ntasks_added`, `all_done`. **No task data**: where a task
   is lives in the store's assignment column (a child's tasks are `store.assigned_to(wid)`,
   its load `store.count(wid)`), and its client in the client column. Each object's methods
   change only itself (`add_child` / `pop_child` touch only the state); `AsyncChildrenScheduler`
   is the one place a move touches both. The invariant -- **every unfinished task is in the
   pool or on exactly one child** -- holds by construction: one assignment per row. Wids are
   never reused (`next_wid()` is the monotonic `wid_counter`), because a child removed for
   recovery keeps its tasks tagged with its wid until `reinstate_child` re-adds it.
   Orchestrators **read** the state; only the scheduler writes it. Don't add parallel per-child
   dicts -- put fields on `Child`; don't put task data on it -- that goes in the store.
   `SchedulerState` is also the checkpoint (`get_state()` = `to_json()`, on the loop) and it
   is **the layout only**: no task is named. A restarted master gets its tasks back from where
   they came from (the root re-queues its initial tasks; the parent resends a sub-master's
   unfinished ones), and `set_state` re-allocates the children (before `start()`), on which the
   assigner then places them anew. Children policies receive `{wid: Child}`.

   **Task placement is event driven.** `await scheduler.queue(update, client_id)` stores the
   tasks (`UNASSIGNED`: the pool); in push mode it also puts their handle array on the private
   `_input` queue. The assigner task (`start()` / `stop()`) places each item in chunks of
   `assign_chunk_size`, yielding between chunks (so a huge update never holds the loop), tags
   placed tasks with `store.assign(idx, wid)`, and puts **one handle array per child per input
   item** on `child.outbox`. Handles no child can take go on `scheduler.unplaced` (the master
   fails them); `scheduler.drained` is set while the store is empty and nothing is being
   placed. Pull mode (work stealing) only pools, and `request(child_id, n)` places on demand.
   The assignment column is the source of truth: queues may hold stale handles, dropped where
   they are consumed (assigner: not `UNASSIGNED`; sender: not tagged with the child's wid). On
   the master, each child has a task `Sender` (`_start_task_sender`, see "Senders" below) on
   its outbox, started with `ready=child.ready` (tasks never go out before the child's
   `NodeUpdate`), window `max_inflight_sends` (default 1), `merge=True`: everything queued
   leaves as one `TaskUpdate`, so placements that pile up behind an ACK go together
   (`_build_task_update` joins the handle arrays, `Outgoing(update, idx)`). A built message is
   fixed: a resend is the same object, never merged with newer work. Delivery calls `delivered(idx)`, and a
   failure is resent or dropped by the child's state (`_task_send_failed`). Teardown closes
   it and a reinstated child gets a new one, so an old resend never reaches the new process.
   No task-flush timer: `task_flush_interval` and `task_buffer_size` no longer affect masters. Recovery:
   `remove_child` frees the resources but **leaves its tasks tagged with its wid**;
   `reinstate_child` re-adds the child and refills its outbox with `assigned_to(wid)`, or, if
   the resources can't be re-allocated, `reassign(wid, UNASSIGNED)` + `requeue` places them on
   the other children (the retry loop and `_give_up_on_child` find no record to act on, so
   nothing else would). A reset (`create_children(reset=True)`, `set_state`) returns a child's
   tasks to the pool. A child given up on (restarts off, retries used up -- including a
   reinstated child that never relaunched, so READY -- or still failing at startup) stays as a
   FAILED record: `_give_up_on_child` is `transition(child_id, FAILED, requeue=True)`. Any
   terminal move (SUCCESS or FAILED) empties the child -- `reassign(wid, UNASSIGNED)`, then
   `requeue=True` places them on the other children and `requeue=False` puts them on
   `unplaced` (failed). SUCCESS is never refused: on `Done` the master moves the child to
   SUCCESS (no requeue), so tasks it still held (e.g. placed after it took `Stop`) are failed
   instead of blocking the stop. Placement skips terminal children, and the stop path waits
   for `all_done` (every child terminal: SUCCESS on `Done`, or FAILED), so it never waits on
   a failed child.

   **One queue per connection, no reliance on order.** Comm has two queues, and each is a
   connection's `"data"` route: `comm.from_parent` (the parent connection) and
   `comm.from_children` (the data server: children **and** ClusterClients). Comm has no
   receive loop and decodes nothing: items are what the connection makes,
   `("data", [sender identity, *message frames])`, verified and deduplicated (`req_res`).
   A removed child is dropped from the server's expected remotes (`update_node_info`). Each
   queue has one consumer per node, which decodes (`decode_identity(frames[0])`,
   `Message.from_byte_array(frames[1:])`) and matches on `msg.MSG_TYPE_ID`: the master's
   `_child_message_monitor` (`IResultBatch` -> `queue_result`, `Status`, `Done`, work
   stealing's `TaskRequest`, of which only the latest queued counts: `_serve_task_request`
   via `call_soon`; a sender with no child record and the `client-` prefix is a
   ClusterClient, whose `TaskUpdate` is routed with its full id; anyone else is dropped),
   `_parent_message_monitor` on both nodes (`TaskUpdate`, `Stop` -> `_parent_stop`,
   `NodeUpdate`), and the worker's `_client_request_handler` (cluster mode; a worker has no
   children, so only `client-` senders). **No message order is
   guaranteed** (no ACKs without `req_res`; resends; windows > 1), so no consumer may rely
   on one:
   - `Done` carries `nresults`, the result rows the child sent up (counted by its parent
     result sender's `on_delivered`). The master keeps `_results_owed[child]` (Done's count
     minus rows received; reset to 0 when a relaunch begins) and moves the child to SUCCESS
     when it hits 0, in either order. If results never come (dropped), it does so
     `send_retries * send_timeout` after the `Done`. Don't go back to "Done means SUCCESS":
     results still on the way had their tasks failed.
   - The handshake (`_sync_with_parent`, bin packing's `_receive_first_task_update`) takes
     messages off `from_parent` until the one it needs and keeps the others, decoded, on
     `_early_from_parent`, which the parent consumer handles first.

   **Child failure: one trigger, one handler.** Only the HB process declares a child dead:
   it stopped pinging (`heartbeat_dead_threshold`), or never pinged within
   `child_startup_timeout` of being registered (a failed launch). Its reports carry the
   child's registration generation, so a report about a previous process is dropped and
   can't touch the relaunch's events. The master never sets the dead events itself
   (`comm.child_dead_event(id)` is read only).
   **Child processes are the `ChildManager`'s** (`orchestrator/child_manager.py`): it owns
   the child executor and talks to the master only through two queues. The master puts
   child `Node` objects on `launch_q` (a batch; a relaunch is a batch of one, with a fresh
   object); the manager launches them (`_launch_children`: one submit each, or with
   `async_mpi` one mpiexec per group, one rank per child, all reading one
   `{host: [child dict, ...]}` file) and runs one `_up` task per process: wait for the first
   heartbeat, deliver the `NodeUpdate`, report `ChildEvent(id, alive=True)`, then wait for
   the dead event and report `alive=False` (both sync steps also end on the dead event, so a
   child that never comes up is reported dead at its startup deadline; a launch error is
   only logged). It never touches the scheduler or the master's `children`: the master
   registers a child with the comm (`_init_child`, before the launch) and unregisters it
   (`_teardown_child`). The master's one consumer, `_child_event_monitor`, moves an up child
   to RUNNING and starts `_recover_child` (a task each) for a dead one -- the only code that
   recovers a child, startup included. One call makes one attempt
   (`scheduler.begin_recovery`, which counts `Child.restarts`, reset on RUNNING); the new
   process is reported like any other. Past `child_restart_retries` the child is given up on.
   `_lazy_init` does not wait for children to come up.
   **Head-node health check** (`node_health_check`, off by default): a master checks only
   its children's head nodes (each child checks its own children), with one command per
   node, ssh by default (`orchestrator/node_health.py`, never mpiexec). The command runs
   `orchestrator/node_check.py` (stdlib only, sent inline): imports, a TCP connect to
   the master's HB address, free memory, all within `node_check_timeout`. It runs only
   when a child dies (nothing is checked before the first launch: a bad head shows up as
   a failed launch): `_recover_child` checks the head first, and a bad one is
   excluded and the child relaunched on its
   other nodes (same id, wid and tasks: `_recover_child` drops the head from the
   removed record's `job_resource` before `reinstate_child`), or given up on if none is
   left. Excluded nodes (`scheduler.exclude_nodes` ->
   `ClusterResource.exclude_nodes`) are never placed again for the life of the process.
   They are not checkpointed: a restarted master starts with none, so a node that failed
   once gets a fresh chance.

   **Result routing is event driven on masters.** Every result batch -- streamed from a child,
   or made by `_fail_tasks` (`store.build_failed_results(idx, ...)`, which also returns the
   rows' handles) -- goes through `scheduler.queue_result(batch, idx=None)`: it looks the uids
   up (unless given `idx`), reads their client codes, finishes the tasks (`finish_tasks(idx)`
   = `release`) and puts the batch, split by row per destination, on the
   submitting client's outbox (`client_outboxes`, made on first use and announced on the
   `new_clients` queue) or on the one `parent_outbox` (a node has one parent). Never call
   `finish_tasks` from the orchestrator. Per destination, a result `Sender`
   (`_start_result_sender`, `merge=True`, window `max_inflight_sends`, default 1) takes an
   item **and everything else already queued** and sends them as one `IResultBatch`. The
   root has no parent sender: its `parent_outbox` is the run's results, returned by `run()`.
   **Workers batch by lingering** (`result_flush_interval`): results finish one at a time
   there, and without batching each would be its own message, landing on the masters.
   `_forward_result` puts each result on its destination's `Sender` (made on first use,
   `linger=result_flush_interval`): after taking a result it waits that long, then sends
   everything queued as one message. No flush timer, no per-destination buffer.
   `result_buffer_size` is no longer read. Masters don't read the interval either.

   **Senders.** Every queue-fed reliable send -- master -> child tasks, results from masters
   and workers -- is one class, `Sender` (`orchestrator/sender.py`). It owns an outbox and a
   loop: take a window slot, *then* an item (or, with `merge`, everything queued; with
   `linger`, first wait that long so more can join), call
   `build(items)`, which returns `Outgoing(msg, data)` (`data` is anything the owner needs
   back, e.g. a TaskUpdate's handles; never sent) or None (nothing to send). A failed send is
   resent as the **same message object** (same `message_id`, so the receiver drops a
   duplicate) in the **same slot** (nothing newer overtakes it), always after `retry_delay`
   (`send_timeout`); `on_failed` can drop it instead. Callbacks run synchronously in the send
   task's done-callback. Items are marked done only on delivery (or drop), so
   `outbox.join()` / `flush(timeout)` mean "delivered" (a flush does not linger). `close()` stops it for good (a resend
   still on its timer does nothing); `unsent()` gives what was never delivered, for
   `{node}_results.bin`. One-off sends (`NodeUpdate`, final `Status`, `Done`) don't
   use it.

   **`Done`, not a final `ResultBatch`.** A node streams every result, and when it finishes it
   delivers everything still queued (`_flush_results` / the worker's final `flush` of its
   senders, bounded by `send_retries * send_timeout`), sends
   its final `Status`, then `Done(nresults)`. The parent marks the child SUCCESS once it has
   received that many results from it (they may arrive after `Done`), failing anything it
   still held. `ResultBatch` is only what `run()` returns and what the `{node}_results.bin`
   fallback holds (results that could not be delivered; no `Done` is sent then).

   **One start path, one stop path.** Only the root is built with tasks (its first
   `queue()`). A child is started by heartbeat sync, then the parent pushes its `NodeUpdate`
   and waits for the ACK, then `transition(RUNNING)` sets `ready` and its sender starts --
   no `NodeRequest` / initial `TaskRequest` round trips, and every child always runs its
   task-update monitor. A sub-master whose children policy has `layout_needs_tasks` (bin
   packing) takes its parent's first `TaskUpdate` before laying out children. No node decides
   by itself that it is finished: every node stops on its parent's `Stop`, its stop signal
   (SIGTERM or `request_stop()`), or its parent dying. **The rule: any stop closes
   everything; results and `Done` go up only when the parent asked (`Stop`).** The root has
   no parent, so its stop signal is the graceful one. `_wait_for_stop_condition` returns
   `graceful`. Graceful, a master's `_wait_for_finish` goes: `Stop` to the children -> every
   child's `Done` -> `_fail_unfinished` (everything still in the
   store, from `scheduler.unfinished()`, via `_fail_tasks`) -> `_flush_results` -> final
   status + `Done` -> `stop()`. Otherwise (SIGTERM on a non-root node, parent dead) it sends
   nothing, `stop()`s and exits 1; the parent resends its unfinished tasks to the relaunch.
   Executor shutdown is one path too: SIGTERM, wait (`timeout`; a master passes
   `child_stop_timeout`), then SIGKILL what is left -- so a child node closes itself and
   removes its own scratch files. There is no `StopType`. A master stops recovering first (its
   event consumer and recovery tasks), then `ChildManager.close()` shuts the executor down
   and only then cancels futures, all **before** `_teardown_child`: cancelling an MPI
   child's future closes its process transport, which kills it mid-stop (the old `.mpi_tmp`
   leak). `loop.run` restores the
   SIGTERM/SIGINT handlers when the loop ends -- uvloop leaves its own installed, so a pool
   process that ran a node would ignore SIGTERM. `tests/test_cluster_stop.py` checks that
   `el.stop()` leaves no process (HB, IO, pool included) and no scratch dir.
   Batch mode lives only in
   `ensemble_launcher.py`: `run_batch(node)` awaits `node.wait_drained()` then calls
   `request_stop()`. Tests that run a node directly use `run_batch` too.

   **Worker scheduler state.** `AsyncTaskScheduler.state` is a `TaskSchedulerState` dataclass
   -- `pending_tasks` (the pending container itself), `running_tasks` (handle -> resource),
   `ncompleted` / `nfailed` (counters), `all_done`. The worker reads it directly; task policies
   get the object itself as `scheduler_state` (read-only, no snapshot is built). It is
   **runtime only**: a worker checkpoints only its comm state (and tuned policy state), not
   its scheduler state or results -- its parent resends whatever has no result. (A restarted
   root worker re-runs its initial tasks.) The worker keys `_task_futures` by handle, reads a
   task's client from the store before `free` releases it, and keeps `_results` by uid
   (results outlive the task).

   **Pending-task containers.** `AsyncTaskScheduler` picks its pending container by policy
   *name*: `"fifo_policy"` gets `PendingTaskQueue` (deque, tasks never scored); everything
   else gets `PendingTaskHeap` (scored). An instance resolves to its name by exact-class
   lookup in the registry, so a `FIFOPolicy` subclass is scored like any custom policy.
   `_monitor_resources` dispatches with a synchronous `pop()` / `requeue(skipped)` pass --
   never sort or scan the whole pending set per cycle; that was O(n log n) per cycle and
   made throughput fall as the queue grew. (`Policy.needs_scheduler_state` is no longer
   read: the live state is passed, so there is nothing to skip.)

   The pass trusts `AsyncLocalClusterResource._resource_available`: a failed allocate never
   clears it, so if it is ever set on a full cluster, backfill tests *every* pending task.
   `deallocate()` therefore sets it **synchronously** (it always runs on the loop thread).
   Deferring the set with `call_soon_threadsafe` let it fire after the freed slot was
   refilled, and that O(pending)-per-completion scan was the main cause of throughput
   falling with batch size. Known, accepted cost: with *mixed* task sizes, backfill still
   scans past big tasks parked at the head to find one that fits (O(pending) per dispatch);
   strict priority does not. Per-shape sub-queues were rejected as too complex given
   per-task affinity.

   Custom policies can be loaded at runtime via env vars `EL_EXTERNAL_POLICY_MODULE` /
   `EL_EXTERNAL_POLICY_PATH` (honoured by `orchestrator/__init__.py` at import time, so
   spawned children pick them up too). Policies of both families take **handles**:
   `get_children_tasks(idx, children, ...)` returns `{wid: handles}`, `get_score(handle, ...)`,
   `on_task_complete(handle=..., ...)`; a child's load is `self.tasks.count(wid)`.

   **Policy state.** Both families mix in `PolicyStateMixin`, giving every policy a
   `self.state` dict seeded from `PolicyConfig.initial_state` and readable/writable from
   outside the run via `PolicyClient` (see below). `on_state_update(changed)` is the hook
   for recomputing derived values. State updates run on the orchestrator's event loop, so
   `set_policy_state` and `on_state_update` **must be synchronous and non-blocking**.

4. **Orchestrator** (`ensemble_launcher/orchestrator/`) — the master/worker tree:
   - `AsyncMaster` — manages a layer of children (sub-masters or workers); the root is always named `"main"`.
   - `ChildManager` — the master's child processes: child executor, launch, up/dead reports (see "Child failure").
   - `AsyncWorker` — leaf node that executes tasks using a task executor.
   - `AsyncWorkStealingMaster` / `AsyncWorkStealingWorker` — work-stealing variant (enabled via `LauncherConfig.enable_workstealing`).
   - `ClusterClient` — connects to a running cluster via checkpoint directory to submit tasks and retrieve `concurrent.futures.Future`s.
     One connection and one background thread running one asyncio loop (front end, result decoding,
     buffer-flush timer); the socket and ACKs are the connection's IOProcess, out of process when
     `io_process` (default: the cluster's `comm_io_process`) and `req_res`. Don't add threads or
     executor hops to it: under the GIL they only add handoffs. When the connection reports
     peer liveness, losing the node (died, hung, restarted) fails every task already sent with
     `NodeConnectionLost`; buffered tasks stay and go out after the reconnect.
   - `PolicyEndpoint` / `PolicyClient` — read and retune a node's policy state while the run is in flight (see below).
   - `discovery.py` — shared checkpoint-directory lookup (`_resolve_node_id`, `read_policy_endpoint`, `discover_policy_nodes`), used by both clients.

5. **EnsembleLauncher** (`ensemble_launcher/ensemble_launcher.py`) — top-level entry point. Reads JSON config or a dict of `Task` objects, auto-configures `LauncherConfig` if not provided, builds the orchestrator tree, and exposes `run()` (blocking) / `start()` + `stop()` (non-blocking cluster mode).

### Node naming convention

Orchestrator nodes follow a hierarchical naming scheme:
- `main` — root master
- `main.w0`, `main.w1` — workers directly under root (nlevels=1)
- `main.m0`, `main.m1` — sub-masters (nlevels=2)
- `main.m0.w0` — worker under sub-master 0

`ClusterClient(node_id="global")` auto-resolves to the root master by reading checkpoints.

### Actors (`ensemble_launcher/ensemble/`: `actor.py`, `peer_endpoint.py`, `actor_pool.py`)

Long-lived stateful objects addressable from outside the run, independent of the task tree.

**Role and topology are separate.** The *role* is who calls (`ActorHandle`) and who answers
(`Actor`, always to the peer a request came from). The *topology* is who binds: **fan-in**
(the actor has a server connection, many handles dial it) or **fan-out** (the handle has a
server connection, many actors dial it). Both classes take **a connection, server or
client**; nothing is public or private, and neither class looks at the connection kind.
That lives in one place, the internal **`_PeerEndpoint(conn)`** (`peer_endpoint.py`, not
exported), which each side owns:
- `send(peer, data)` / `recv() -> (peer, msg_id, data)`, batching (priority queue, grouped
  per peer, groups sent side by side), `send_retries`, dedup by msg id (LRU 10 000). A
  `None` peer means `default_peer`; with no default `send` raises ValueError (a client
  endpoint's default is its one peer, named `"{remote_identity}:{remote_secret}"`; server
  peers are keyed by sender identity, `"name:secret"`). Wire frames are
  `cloudpickle((msg_id, data))`.
- **Ready = heard from.** A client endpoint says hello (a ping) on open and repeats it each
  tick until answered; a server endpoint answers a new (or recovered) peer at once. So
  whoever dialed learns the other side is up, in both topologies -- no ready sentinel, no
  discovery file. `ready_timeout`: a peer waited for (`wait_ready`) and not heard from in
  time is lost (`"not ready after Ns"`).
- **Symmetric liveness.** Every `heartbeat_interval` each side pings its peers and answers
  pings with pongs (so a side's timeout depends only on its own settings). Silent for
  `heartbeat_timeout` -> lost (`on_peer_lost`, `lost(peer)`); anything heard later makes it
  ready again. A server stops pinging a lost peer; messages that fail to send to a lost or
  forgotten peer are dropped, not retried for ever. `forget(peer)` ignores it for good but
  keeps why it was lost.
- `@action` marks a method as remotely callable; `actor(fn)` returns an `Actor` subclass with
  a `call` action. `Actor(name, conn, ...)` runs its own process and event loop (`__call__`,
  or `create_task` for the cluster); the endpoint is built in that process (`_init_runtime`).
  Hooks for subclasses: `_start_loops`, `_next_request`, `_reply` (multi-node vLLM: only
  rank 0 opens the connection and forwards requests to the other ranks over PUB/SUB).
- `Actor.create_handle(conn, default_actor_id=..., ...)` gives an `ActorHandle` with the
  class's actions as methods taking `actor_id=` (needed on a server connection unless
  `default_actor_id` is set).
- **Calls are matched by request id** (= the msg id). The actor replies `(action, result,
  req_id, ok)`; an action that raises replies `ok=False` with its error (type, message,
  traceback tail) and the caller gets `ActorCallError`; a lost actor fails its pending calls
  with `ActorLost`. Run calls side by side (`asyncio.gather`); calls queued for one actor
  leave in one ZMQ message. A successful `stop` marks the actor lost (`"stopped"`) and
  forgotten.
- An action that blocks the actor's loop (`run_in_executor=False`, or sync code in an
  `async def`) stops its pings and pongs, so it must finish within the peers'
  `heartbeat_timeout`.
- `orphan_timeout` (default None): the actor stops when no peer has been heard from for that
  long (pings count, so: no live peer). Same rule in both topologies.
- **Hosting.** A server connection's address is fixed when it is made, before the actor is
  shipped. An actor submitted to the cluster (host unknown) should therefore be fan-out:
  it dials a server the caller owns, as `ActorPool` does. Fan-in fits when the actor's host
  is known (local runs, or the process that made the connection).
- `ActorPool(name, conn, actor_class, ...)` is an `Actor` that runs child actors as
  cluster tasks: it answers on its own connection (either kind) and reaches its children
  through an `ActorHandle` on its own server, each child dialing it via `create_child_pipe`
  (fan-out). A handle made with
  `ActorPool.create_handle(conn, actor_class=...)` has the wrapped actor's actions; each call
  takes a free call slot (`_free_slots_by_child`: a queue holding a child's name once per
  free slot -- a semaphore whose permits say which child; a child that leaves stops putting
  its name back and stale entries are skipped) and runs there, outside the pool's own worker
  slots. `autoscale=AutoscaleConfig(min_actors, max_actors, max_inflight_per_actor,
  idle_timeout, ...)` sizes it by load (calls running + waiting), checked every
  `scale_interval`, starting from `min_actors` (default config: one actor; fixed size n is
  `min_actors=max_actors=n`). `mode="manual"` (for actors whose work bypasses the
  pool) has no scaling loop: the pool starts with
  `min_actors` and changes size only by the `add_actors(n)` / `remove_actors(n)` actions;
  a lost actor is dropped, not replaced. `get_status()` lists the actors by name (`ready` / `starting` / `retiring`) and every
  actor `lost` since the start, with why (retired ones are not lost); `add_actors` /
  `remove_actors` return it. `call_all(action)` runs an action on every
  ready actor (`{name: result}`, e.g. every server's `get_address`). Membership is one `Member` record per child in `_members`; children are named
  `{pool}-child-{counter}` (never reused; a `name` in `actor_kwargs` is ignored), and a child leaves only through its handle's `lost` event, watched by one task per child
  (`_watch_member`): it confirmed `stop` (retiring = mark `RETIRING` + send `stop`, nothing
  more; the handle marks a stopped actor lost), missed heartbeats, or was not ready within
  `child_ready_timeout`. Only the last two are recorded in `get_status()["lost"]`.
  Note: a child that kills its own process breaks the worker's `ProcessPoolExecutor`, which
  then kills every pool process (the ActorPool's included).
  Slot bookkeeping is one context manager, `_use_slot()` (counts `_calls` while waiting
  and running, the child's `inflight` while running, gives the slot back); subclasses
  route their own work through it. Hooks: `_on_member_ready(m)` runs after a child's
  ready signal and *before* it gets slots (raising retires it), `_on_member_removed(m)`
  when it leaves.
- `OnlineVLLMPool` (`inference/online_vllm_pool.py`) is an `ActorPool` of servers
  (default `OnlineVLLMInference`; any class with a `get_address` action) behind one HTTP
  router: aiohttp server and client on the pool's loop (one shared `ClientSession`, no
  connection cap, bodies passed through undecoded; request bodies up to 1 GiB). httpx was
  ~10x slower and degraded as more requests were in flight (296 req/s at 128 vs ~5k for
  aiohttp; `benchmarks/benchmark_online_vllm_pool.py` measures the router against direct
  calls). Any request (method, path, query, headers, body) goes to a ready child in
  one `_use_slot()` held until the response is fully streamed back, so HTTP requests are
  the load and `mode="load"` scales on them. Unreachable child: 502, no retry (may not be
  idempotent). Child addresses come from `_on_member_ready`. The pool's
  `get_address` is the router; `call_all("get_address")` gives the servers. `stop` closes
  the router first (in-flight requests get `child_stop_timeout`), then the base stop;
  `on_stop` closes it too (orphaned pool); `AppRunner(shutdown_timeout=child_stop_timeout)` bounds the wait. A `port` in the children's `server_args` is
  dropped: `OnlineVLLMInference` takes a free port (8001-9000) when none is given, and
  runs `vllm serve` from `inference/serve_vllm.sh` in a subprocess (waits for `/health`;
  the actor stops if the server dies).
- **Servers start on an action, so the pool can stage weights first.**
  `OnlineVLLMInference(autostart=True)` starts its server in `on_start` (standalone use);
  with `autostart=False` it waits for `start_server(cache_dir=None)` (idempotent; the slow
  `_setup_env` runs in a thread so heartbeats keep going; `max_workers=4` so `get_address`
  / `stop` don't queue behind it). `get_host` gives the MPI host name. `OnlineVLLMPool`
  asserts `model` and `cache_dir` in `actor_kwargs`, always passes `autostart=False` (its
  children follow that contract: `start_server`, `get_host`, `get_address`), and its
  `_on_member_ready` does the whole setup -- no separate "alive" hook: the base pool
  already gives alive (handle ready) -> `_on_member_ready` -> slots. With `stage_weights`
  (default; False: just `start_server()` from the shared `cache_dir`): at start the pool copies `cache_dir` to
  `node_local_cache` on its own node (`copy_model.sync_to_root`, `sync_tool` rsync by
  default or dsync), while the first children launch; per child: `get_host` ->
  `_stage(host)` -> `start_server(cache_dir=node_local_cache)`. `_stage` keeps **one
  future per host** (`_host_copies`, made when first queued: pending while waiting or
  copying, done when copied), so a host is copied to once however many children it
  runs; one long-lived `_stage_loop` takes a host off `_stage_queue` plus every other
  queued one and copies to all of them in one MPI job (`copy_model.ascatter_to_hosts`:
  `--hosts source,targets`, so rank 0, the reader, is the pool's node; async, killed on
  cancel). A failed copy is not a failed child: it starts from the shared `cache_dir`,
  and the host's future is dropped so a later child retries. The two copy steps are
  `_copy_to_pool` / `_scatter(hosts)`, overridden in `tests/vllm_pool_fixtures.py`.
  Because setup now includes the server start, the pool's `on_start` returns once
  children are *alive*, before they serve: requests wait for a slot, and tests wait for
  `ready` in `get_status()`. A real scatter can't be tested on one machine (every rank
  would read and write one file); `tests/test_copy_model.py` uses a stand-in launcher.

`PolicyEndpoint` resembles a fan-in actor — see the next section for where it differs.

### Policy state and `PolicyClient`

Lets an external controller read and retune scheduling-policy state mid-run, so policies
can react to *workflow* state and not just the `SchedulerState` they are handed per call.

- **`PolicyEndpoint`** (`orchestrator/policy_endpoint.py`) — one per node. Same shape as a
  fan-in `Actor` (dedicated ROUTER, here with address + secret written to
  `{node}_policy.ckpt` / `{node}_policy_secret`) with one deliberate difference: **it has no
  event loop of its own**. Its serve coroutine is an `asyncio.create_task` on the
  orchestrator's existing loop, and `apply()` is fully synchronous — which is what makes a
  tune atomic with respect to every policy decision without any locking.
- Masters register their children policy under kind `"children"`; workers register their
  task policy under kind `"task"`.
- **`PolicyClient(checkpoint_dir, node_id=...)`** (`orchestrator/policy_client.py`) — sync,
  background-thread client (mirrors `ClusterClient`, not `ActorHandle`) with `get_state` /
  `set_state`. `PolicyGroupClient` fans out across nodes; the group call is *not* atomic
  across nodes, though each node is individually all-or-nothing.
- Requires `checkpoint_dir`, plus `cluster=True` or `enable_policy_client=True`. Tuned
  state is checkpointed to `{node}_policy_state.json` and restored on restart, so it
  survives `restart_children_on_failure`.
- **`rescore` defaults to `False`.** A task's priority is cached in the pending heap at
  enqueue time, so a plain `set_state` only affects work submitted *afterwards*.
  `set_state(..., rescore=True)` calls `AsyncTaskScheduler.reprioritize_pending()` to
  re-score the pending heap in place — worker-only (masters report `rescored: None`,
  since the children-policy analogue would tear down live child processes).
- If `set_state` raises — typically a poison state whose `get_score` throws, surfacing
  inside the rescore — the endpoint rolls the state back, so a failed tune is a no-op.

Gotchas worth knowing before touching this code:
- `PendingTaskHeap.rescore` mutates `self._heap` in place rather than swapping in a fresh
  heap, because the heap owns the `asyncio.Event` that `_monitor_resources` parks on.
  Replacing the object orphans that Event and silently deadlocks dispatch.
- The IOProcess receive loop (`IOProcess._recv_loop`) only verifies and ACKs when
  `req_res=True`, and in that mode it auto-ACKs and strips the msg_id frame. So the policy wire format carries no msg_id, correlating
  replies by an explicit `request_id` instead.
- `ServerConnection.verify_sender` short-circuits to `True` when no expected remotes are
  configured, which is exactly this endpoint's situation — so the shared-secret check is
  enforced at the application layer in `PolicyEndpoint._handle`, not by the connection.
- `AsyncConnection.send()` (really `IOProcess._send`) does **not** retry internally; it
  returns `False` on ACK timeout.
  Retrying is the caller's job.

### Key configuration types (`ensemble_launcher/config/config.py`)

`SystemConfig` — describes one node: `ncpus`, `ngpus`, `cpus` (list of IDs), `gpus` (list of IDs or strings for overloading).

`LauncherConfig` — controls the entire orchestration:
- `comm_name`: `"async_zmq"` only (sync backends removed)
- `task_executor_name`: `"async_processpool"` | `"async_mpi"` | list for mixed workloads
- `child_executor_name`: executor used to launch sub-master/worker processes
- `nlevels`: hierarchy depth (0=worker only, 1=master+workers, 2=master+sub-masters+workers)
- `cluster`: enables long-lived cluster mode + `ClusterClient` API (also implies a policy endpoint)
- `checkpoint_dir`: where the cluster writes its ZMQ address for clients to discover
- `enable_workstealing`: switches to `AsyncWorkStealingMaster`
- `enable_policy_client`: serves the `PolicyEndpoint` without requiring `cluster=True`
- `children_scheduler_policy` / `task_scheduler_policy`: policy names (defaults
  `simple_split_children_policy` / `fifo_policy`)
- `policy_config`: `PolicyConfig(nlevels, nchildren, leaf_nodes, strict_priority, initial_state)`
- `req_res`: enables ACK-based guaranteed delivery at the comm layer (default `True`)
- `send_retries`: number of retry attempts on ACK timeout, only when `req_res=True` (default `10`)
- `send_timeout`: per-attempt ACK timeout in seconds, only when `req_res=True` (default `1.0`)
- `comm_io_process`: run each node's data connections (socket, ACKs, sends) in a process of
  their own, so a busy event loop can't delay ACKs (default `False`; `req_res=True` only)

### Cluster / MCP mode

When `cluster=True`, the orchestrator runs as a background service. `ClusterClient` reads the checkpoint directory to find the ZMQ address and submit tasks dynamically.

`ensemble_launcher/mcp/Interface` wraps FastMCP and connects to a running cluster:
- `@interface.tool` — single-task MCP tool
- `@interface.ensemble_tool` — batch ensemble MCP tool
SSH tunnel helpers for HPC login→compute node are in `ensemble_launcher/mcp/utils.py`.

### Mailbox and the task CLI (`ensemble_launcher/mailbox/`)

A persistent mailbox in front of a cluster node, so short-lived commands can run tasks:
`el submit / run / status / wait / result / ls / cancel` put and read batches in the mailbox,
and a `MailboxBridge` (`el bridge`, or started by `el start` when `LauncherConfig.mailbox`
is set; `el stop` stops it first) takes them, sends them to the node, and writes results
back. Design and the Redis layout, step by step: `ideas/04-mailbox.md`.
- The mailbox itself lives on a server (Redis); processes reach it through a
  `MailboxClient` (`client/base.py`, the contract). `RedisMailboxClient` (`client/redis.py`) is the only
  backend, chosen by URL scheme (`create_mailbox_client`). redis-py is the `mailbox` extra.
- **The server is EL's too, if wanted**: `el mailbox start / stop / status / url` run it from
  a data dir (`./.el/mailbox`; tasks survive restarts) and it outlives clusters. `el start`
  with a `MailboxConfig` without `url` uses it, starting it if needed; `el stop` leaves it.
  Backends come in pairs under one registry name: a `MailboxClient` and, if EL can run its
  server, a `MailboxServer` (`server/base.py`; Redis: `server/redis.py`). Shared types (states,
  state codes, `BatchInfo`, `BatchResults`, claims, `ResultChunk`) are in `schema.py`;
  `registry.py` and `bridge.py` sit at the top.
- **Nothing between `el submit` and the node encodes or decodes a task, nor a result on the
  way back.** Every put is one batch, stored as the frames of one `TaskUpdate`
  (`put_tasks` = `TaskUpdate.from_tasks(...).to_byte_array()` + `put`; a single submit is a
  batch of one), one work-queue entry per batch. The bridge sends those frames as they are
  (`TaskUpdate.select` for a subset after a release), and writes results back as the
  `IResultBatch` rows they came in (`encode_result_row` payloads; `IResultBatch.select` per
  batch). Don't add a `decode_task` / `to_results()` on that path: that was three encodes
  per task.
- **The batch is the only unit: no Redis key per task.** One id: the batch id
  (`new_batch_id`, 16 random bytes, made by the CLI; raw in Redis, hex in the API and CLI).
  A task is `(batch, row)`; `el submit` is a batch of one, so its id is the batch id, and
  commands take `--row R` for one task of a bigger batch. Results are appended per batch:
  `b:{batch}:r:f` (payloads), `:r:o` (end offsets, int64), `:r:r` (their rows, int32);
  success is the row's state (`done` / `failed`), and a row with no result row (cancelled,
  dependency failed, lost) gets its reason from its state and the batch's `error`. Only the
  batch has a doorbell (`:w`); waiting on some rows polls their state bytes. Don't
  reintroduce per-task keys (`t:{uid}`, `w:{uid}`, `rdeps:{uid}`): finishing a task cost ~6
  Redis calls inside the script, and a 1M-task complete held Redis for seconds (`BUSY`).
  **The bridge sends every attempt with fresh uids** (it replaces the uids frame and maps
  them back to rows): a node still holding a uid drops a resend of it and routes the result
  to the earlier sender, so a reclaimed task would never finish.
- **State is one bitmap per state** (`b:{batch}:s:{state}`, bit r = row r; a row is in
  exactly one), the only copy; a count is its `BITCOUNT` (no counts stored). Attempts are a
  thermometer (`:a{k}`: rows sent at least k times; `amax` in the hash). Rows travel as
  bitmaps too (`_row_mask`; queue entries' `rows`), so a move is a few `BITOP`s in
  C (`part = S_from AND rows`, then `S_from ^= part`, `S_to |= part`), never a Lua loop
  over rows: a 1M-row take is milliseconds (it was 1.7 s as one byte per row). A take
  returns frames only up to 1 MB; bigger ones are plain `GET`s (Lua copies hold Redis).
  Readers slice rows out of the stored frames with `GETRANGE` (`task_info`, `task`);
  `row_states` / `results` unpack the bitmaps over the rows' span.
- **Ack late, on purpose**: a taken stream entry stays on the bridge's pending list until
  none of its rows is out (each `XACK` is followed by `XDEL`). Takeover of a dead bridge's
  entries is by **heartbeat** (`bridge:{consumer}` key), never by task age (`XAUTOCLAIM`
  would rerun long tasks). Delivery is at-least-once.
- States: `queued -> submitted` in one move at take, sent right after (no `claimed`).
  `cancel` works until then. `--after` (dependencies) applies to a whole batch and takes
  batch ids only (met when all its tasks are `done`, failed at its first failure).
- **A task's state changes only in one Lua script, `_MOVE`**, which works on
  `(batch, rows)` only -- creation (a move from `new`), take, release, complete (which also
  appends the results), cancel, and settling dependent batches (`check_dependencies`:
  `held` / `failed` / `queued`; a batch's outcome settles them in the same call). The legal
  moves are `schema.TRANSITIONS` (its Lua table is generated from it); what entering or
  leaving a state also does (queue entries and acks, held set, `rdeps_b`, the doorbell,
  expiry, the batch's `error`) lives only there. `complete` sends one move per
  `_ROWS_PER_SCRIPT` rows (10 000), so no call holds Redis for long. Python only builds calls
  (`_add_move`) and sends them (`_run`, plain `EVALSHA`). Don't write a state anywhere else.
- **The bridge** uses `ClusterClient(...).connection` only (the client is never started):
  its own asyncio loop thread runs the connection; the caller's thread takes one entry and
  sends it (no window, batch size or flush timer); a result thread splits each received
  `IResultBatch` per mailbox batch into `ResultChunk`s (nothing decoded) and `complete`s
  what it has drained. Mailbox I/O never runs on the loop. A result for a uid
  not in flight (after a release, or a false "dead") is dropped. Peer loss releases
  everything in flight.
- `el submit-batch` expands an ensemble (`--param`, `--relation`, or `-f`) with
  `expand_ensemble` (shared with `TaskFactory`; `linspace` is parsed, never `eval`ed) and
  puts it as one batch; `b:{batch}:w` rings when the last task finishes. `el submit -f`
  does the same. `el ls` lists batches.
- Benchmarks: `benchmarks/benchmark_mailbox_put_take.py` (put / take alone) and
  `benchmark_mailbox_e2e.py` (`el submit-batch` -> mailbox -> `el bridge` -> an echo node
  and back -> results read); both also time an old checkout's put first on `PYTHONPATH`
  (run from outside the repo).
- `--call MODULE:FUNCTION` (`submit`, `run`, `submit-batch`) runs a function instead of a
  command, its arguments after `--`. Pickled **by reference** (`serialize_executable_by_value
  =False`): it must be importable on the cluster, because the default executor's process
  pool (stdlib `ProcessPoolExecutor`) ships functions with plain `pickle`.
- Tests need `redis-server` (`tests/redis_fixture.py` starts one on a free port; skipped
  without it). CI installs it.

### Checkpointing & Profiling

- Checkpoints written to `checkpoint_dir/`, one directory per node-id segment
  (`main.m0.w0` → `<ckpt>/main/m0/w0/`). Per node: the cluster ZMQ address, plus
  `{node}_policy.ckpt` / `{node}_policy_secret` / `{node}_policy_state.json` for the
  policy endpoint. Secret files are written `chmod 0600`.
- Logs written to `logs/master-*.log` and `logs/worker-*.log`
- Profiling is external, via py-spy: `el profile --checkpoint-dir X --node main --node 'main.m*'`
  (`profiling/pyspy.py`) reads each node's host/pid from `{node}_meta.json` and runs
  `py-spy record` on that host, over ssh when remote. Traces land in
  `profiles/{node}_pyspy.json`; `python -m ensemble_launcher.profiling.merge_traces` shifts
  py-spy's relative timestamps by each sidecar's `start_us`, gives every node its own pid, and
  remaps py-spy's 64-bit pthread ids to small tids named by role (`event-loop`, `thread-pool N`)
  -- Perfetto's JSON importer folds raw ones onto a single track.
  There is no in-process profiler (`EventRegistry` / `LauncherConfig.profile` were removed).

### Auto-configuration logic

When `launcher_config=None`, `EnsembleLauncher.__init__` auto-selects:
- If all tasks have `nnodes*ppn == 1` → `async_processpool`; otherwise `async_mpi`
- 1 node → `nlevels=0`, `async_zmq`
- 2–64 nodes → `nlevels=1`; 65–2048 → `nlevels=2`; 2048+ → `nlevels=3`
