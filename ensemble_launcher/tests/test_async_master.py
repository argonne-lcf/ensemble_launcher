import asyncio
import logging
import socket
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from utils import echo, echo_stdout

from ensemble_launcher.comm.messages import Done, IResultBatch, Result, TaskRequest, TaskUpdate
from ensemble_launcher.config import (
    LauncherConfig,
    MPIConfig,
    PolicyConfig,
    SystemConfig,
)
from ensemble_launcher.ensemble import Task
from ensemble_launcher.ensemble_launcher import run_batch
from ensemble_launcher.helper_functions import get_nodes
from ensemble_launcher.orchestrator import AsyncMaster
from ensemble_launcher.orchestrator.sender import Outgoing
from ensemble_launcher.scheduler.child_state import ChildState
from ensemble_launcher.scheduler.resource import (
    JobResource,
    NodeResourceList,
)
from ensemble_launcher.scheduler.state import Child, SchedulerState
from ensemble_launcher.taskstore import UNASSIGNED, SegmentTaskStore

pytestmark = pytest.mark.core


@pytest.mark.asyncio
async def test_async_master(nlevels=1, ntask_per_core=1):
    ##create tasks
    tasks = {}
    for i in range(12 * ntask_per_core):
        tasks[f"task-{i}"] = Task(
            task_id=f"task-{i}", nnodes=1, ppn=1, executable=echo, args=(f"task-{i}",)
        )

    print(tasks.keys())
    nodes = [socket.gethostname()]
    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=12, cpus=list(range(1, 13)))
    )
    job_resource = JobResource(resources=[sys_info], nodes=nodes)

    m = AsyncMaster(
        "test",
        LauncherConfig(
            return_stdout=True,
            comm_name="async_zmq",
            policy_config=PolicyConfig(nlevels=nlevels),
            child_executor_name="async_processpool",
            task_executor_name="async_processpool",
            log_level=logging.DEBUG,
            heartbeat_interval=0.1,
            heartbeat_dead_threshold=2.0,
            master_logs=True,
            worker_logs=True,
            task_flush_interval=0.5,
            result_flush_interval=0.5,
        ),
        job_resource,
        tasks,
    )

    resultbatch = await run_batch(m)
    results = {r.task_id: r.data for r in resultbatch.data}

    assert len(results) > 0 and all(
        [result == f"Hello from task {task_id}" for task_id, result in results.items()]
    ), f"{[result for task_id, result in results.items()]}"


@pytest.mark.asyncio
async def test_async_mpi_master(nlevels=1):
    ##create tasks
    tasks = {}
    for i in range(12):
        tasks[f"task-{i}"] = Task(
            task_id=f"task-{i}",
            nnodes=1,
            ppn=1,
            executable=echo_stdout,
            args=(f"task-{i}",),
        )

    nodes = get_nodes()
    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", cpus=list(range(1, 13)), ncpus=12)
    )
    job_resource = JobResource(resources=[sys_info] * len(nodes), nodes=nodes)

    m = AsyncMaster(
        "test",
        LauncherConfig(
            return_stdout=True,
            comm_name="async_zmq",
            child_scheduler_policy="simple_split_children_policy",
            policy_config=PolicyConfig(nlevels=nlevels, nchildren=2),
            child_executor_name="async_mpi",
            task_executor_name="async_mpi",
            log_level=logging.INFO,
            mpi_config=MPIConfig(flavor="test"),
            sequential_child_launch=True,
            heartbeat_interval=0.1,
            heartbeat_dead_threshold=2.0,
            master_logs=True,
            worker_logs=True,
            task_flush_interval=0.5,
            result_flush_interval=0.5,
        ),
        job_resource,
        tasks,
    )

    resultbatch = await run_batch(m)
    results = {r.task_id: r.data for r in resultbatch.data}

    assert len(results) > 0 and all(
        [
            result.split(",")[0].strip() == f"Hello from task {task_id}"
            for task_id, result in results.items()
        ]
    ), f"{[result for task_id, result in results.items()]}"


def _batch_master(tasks, ncpus=4):
    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=ncpus, cpus=list(range(1, ncpus + 1)))
    )
    return AsyncMaster(
        "test",
        LauncherConfig(
            comm_name="async_zmq",
            policy_config=PolicyConfig(nlevels=1, nchildren=2),
            child_executor_name="async_processpool",
            task_executor_name="async_processpool",
            heartbeat_interval=0.1,
            heartbeat_dead_threshold=2.0,
            result_flush_interval=0.5,
        ),
        JobResource(resources=[sys_info], nodes=[socket.gethostname()]),
        tasks,
    )


@pytest.mark.asyncio
async def test_batch_run_with_zero_tasks_returns():
    """Nothing to do: wait_drained resolves at once and the run stops through the one stop path."""
    resultbatch = await asyncio.wait_for(run_batch(_batch_master({})), timeout=120)
    assert resultbatch.nresults == 0


@pytest.mark.asyncio
async def test_batch_run_fails_unplaceable_task():
    """A task no child can take is failed at once, so the run still drains and returns."""
    tasks = {
        "ok": Task(task_id="ok", nnodes=1, ppn=1, executable=echo, args=("ok",)),
        "big": Task(task_id="big", nnodes=3, ppn=1, executable=echo, args=("big",)),
    }
    resultbatch = await asyncio.wait_for(run_batch(_batch_master(tasks)), timeout=120)
    results = {r.task_id: r for r in resultbatch.data}
    assert results["ok"].success and results["ok"].data == "Hello from task ok"
    assert not results["big"].success and "Routing failed" in results["big"].exception


# ---------------------------------------------------------------------------
# Windowed flushes, against a stub comm and scheduler -- no processes launched
# ---------------------------------------------------------------------------


class _StubComm:
    """Records every flush send; `behavior[dest]` decides how each one goes."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.sent = []  # (dest, msg) in send order
        self.active = 0
        self.max_active = 0

    async def _send(self, dest, msg):
        if msg.message_id is None:  # the real comm assigns it once, on first send
            msg.message_id = uuid.uuid4().bytes
        self.sent.append((dest, msg))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            return await self.behavior[dest](msg)
        finally:
            self.active -= 1

    async def send_message_to_child(self, child_id, msg, retries=1):
        return await self._send(child_id, msg)

    async def send_message_to_parent(self, msg, retries=1):
        return await self._send("parent", msg)


class _RunningChildren(dict):
    """Every child the flush code asks about exists and is RUNNING unless a test says otherwise."""

    def get(self, child_id, default=None):
        if child_id not in self:
            self[child_id] = Child(id=child_id, wid=len(self), job_resource=None,
                                   state=ChildState.RUNNING)  # fmt: skip
        return dict.__getitem__(self, child_id)

    def __getitem__(self, child_id):
        return self.get(child_id)


class _StubScheduler:
    def __init__(self):
        self.tasks = SegmentTaskStore()
        self.state = SchedulerState(node_id="test", children=_RunningChildren())
        self.delivered_idx = []
        self.queued_results = []  # (batch, handles) handed to queue_result
        self.parent_outbox = asyncio.Queue()
        self.client_outboxes = {}
        self.new_clients = asyncio.Queue()

    def queue_result(self, batch, idx=None):
        self.queued_results.append((batch, idx))

    def fail(self, child_id):
        self.state.children.get(child_id).state = ChildState.FAILED

    def delivered(self, idx):
        self.delivered_idx.extend(np.asarray(idx).tolist())


def _ok():
    async def send(msg):
        return True

    return send


def _fail_then_ok(first):
    """Fail the first send (False, or raise `first` if it is an exception), then succeed."""
    calls = []

    async def send(msg):
        calls.append(msg)
        if len(calls) == 1:
            if isinstance(first, Exception):
                raise first
            return False
        return True

    return send


def _gated(gate: asyncio.Event):
    async def send(msg):
        await gate.wait()
        return True

    return send


def _make_flush_master(behavior, **config):
    m = AsyncMaster("test", LauncherConfig(**config))
    m._event_loop = asyncio.get_running_loop()
    m.logger = logging.getLogger("test_flush")
    m._comm = _StubComm(behavior)
    m._scheduler = _StubScheduler()
    return m


def _start_sender(m, child_id, ready=True):
    """What _init_child does for a child's sending: start its task sender."""
    child = m._scheduler.state.children.get(child_id)
    if ready:
        child.ready.set()
    m._start_task_sender(child_id)
    return child


def _queue_tasks(m, child_id, *task_ids):
    """Put tasks in the master's store and on the child, as one outbox item -- what the
    scheduler's assigner does for one incoming update."""
    tasks = [Task(task_id=tid, nnodes=1, ppn=1, executable="echo") for tid in task_ids]
    store = m._scheduler.tasks
    idx = store.add(TaskUpdate.from_tasks(tasks))
    child = m._scheduler.state.children.get(child_id)
    store.assign(idx, child.wid)
    child.outbox.put_nowait(idx)
    return idx


async def _stop_senders(m):
    for sender in m._task_senders.values():
        await sender.close()


def _names(m, uids):
    """Task names for the uids a message carries (read through the store's inverse map)."""
    store = m._scheduler.tasks
    return [store[h].task_id for h in store.lookup(uids).tolist()]


async def _wait_until(cond, timeout=5.0):
    async def poll():
        while not cond():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


@pytest.mark.asyncio
async def test_task_flush_slow_child_does_not_delay_fast_child():
    async def slow(msg):
        await asyncio.sleep(3.0)
        return True

    m = _make_flush_master({"A": slow, "B": _ok()})
    _start_sender(m, "A")
    _start_sender(m, "B")
    _queue_tasks(m, "A", "a0")
    _queue_tasks(m, "B", "b0")

    start = time.monotonic()
    await _wait_until(lambda: [d for d, _ in m._comm.sent].count("B") == 1
                      and not m._task_senders["B"].inflight)  # fmt: skip
    assert time.monotonic() - start < 1.0
    assert m._task_senders["A"].inflight  # A's send is still out
    await _stop_senders(m)


@pytest.mark.asyncio
async def test_child_not_ready_does_not_hold_up_others():
    m = _make_flush_master({"A": _ok(), "B": _ok()})
    _start_sender(m, "A", ready=False)
    _start_sender(m, "B")
    _queue_tasks(m, "A", "a0")
    _queue_tasks(m, "B", "b0")
    await _wait_until(lambda: m._comm.sent)
    await asyncio.sleep(0.05)
    assert [d for d, _ in m._comm.sent] == ["B"]
    m._scheduler.state.children["A"].ready.set()  # A's NodeUpdate delivered
    await _wait_until(lambda: len(m._comm.sent) == 2)
    await _stop_senders(m)


@pytest.mark.asyncio
async def test_task_default_window_is_one_and_what_waits_merges():
    gate = asyncio.Event()
    m = _make_flush_master({"A": _gated(gate)})
    _start_sender(m, "A")
    _queue_tasks(m, "A", "t0")
    await _wait_until(lambda: m._comm.active == 1)
    for i in range(1, 4):  # three placements pile up behind t0's ACK
        _queue_tasks(m, "A", f"t{i}")
    await asyncio.sleep(0.05)
    assert m._task_senders["A"].inflight == 1
    gate.set()
    await _wait_until(lambda: len(m._comm.sent) == 2 and not m._task_senders["A"].inflight)
    assert m._comm.max_active == 1
    assert [_names(m, msg.uids()) for _, msg in m._comm.sent] == [["t0"], ["t1", "t2", "t3"]]
    await _stop_senders(m)


@pytest.mark.asyncio
async def test_task_window_cap():
    gate = asyncio.Event()
    m = _make_flush_master({"A": _gated(gate)}, max_inflight_sends=2)
    child = _start_sender(m, "A")
    for i in range(2):  # one at a time, so each takes its own slot
        _queue_tasks(m, "A", f"t{i}")
        await _wait_until(lambda n=i + 1: m._comm.active == n)
    for i in range(2, 5):  # no slot left: these wait, and leave together
        _queue_tasks(m, "A", f"t{i}")
    await asyncio.sleep(0.05)
    assert m._task_senders["A"].inflight == 2

    gate.set()
    await _wait_until(lambda: len(m._comm.sent) == 3 and not m._task_senders["A"].inflight)
    assert m._comm.max_active == 2
    assert [msg.ntasks for _, msg in m._comm.sent] == [1, 1, 3]
    assert sorted(m._scheduler.delivered_idx) == m._scheduler.tasks.assigned_to(child.wid).tolist()
    await _stop_senders(m)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [False, RuntimeError("boom")], ids=["nack", "raise"])
async def test_failed_task_update_resent_as_same_object(first):
    # Window 1: "before anything newer" only holds when the failed send holds the only slot.
    m = _make_flush_master({"A": _fail_then_ok(first)}, send_timeout=0.05, max_inflight_sends=1)
    _start_sender(m, "A")
    _queue_tasks(m, "A", "t0", "t1")
    await _wait_until(lambda: m._comm.sent)  # the first send failed; its resend waits
    _queue_tasks(m, "A", "t2")  # newer work: never merged into the message being resent

    await _wait_until(lambda: len(m._comm.sent) == 3 and not m._task_senders["A"].inflight)

    (_, first_msg), (_, resent), (_, newer) = m._comm.sent
    assert resent is first_msg  # resent from the done-callback, before anything newer
    assert resent.message_id == first_msg.message_id is not None
    assert _names(m, newer.uids()) == ["t2"]
    await _stop_senders(m)


@pytest.mark.asyncio
async def test_failed_task_update_to_recovering_child_is_dropped():
    async def nack(msg):
        m._scheduler.state.children["A"].state = ChildState.RECOVERING
        return False

    m = _make_flush_master({"A": nack})
    _start_sender(m, "A")
    _queue_tasks(m, "A", "t0")
    await _wait_until(lambda: m._comm.sent and not m._task_senders["A"].inflight)
    await asyncio.sleep(0.05)
    assert len(m._comm.sent) == 1  # not resent: recovery resends through the new outbox
    _queue_tasks(m, "A", "t1")  # the slot was freed, so the next item still goes out
    await _wait_until(lambda: len(m._comm.sent) == 2)
    assert _names(m, m._comm.sent[1][1].uids()) == ["t1"]
    await _stop_senders(m)


@pytest.mark.asyncio
async def test_failed_task_update_to_terminal_child_fails_tasks():
    async def nack(msg):
        return False

    m = _make_flush_master({"A": nack})
    m._scheduler.fail("A")
    _start_sender(m, "A")
    _queue_tasks(m, "A", "t0", "t1")

    await _wait_until(lambda: m._scheduler.queued_results)

    ((batch, idx),) = m._scheduler.queued_results  # routed directly, no task created
    assert len(idx) == 2 and batch.uids() == m._scheduler.tasks.uids(idx)
    assert [(r.task_id, r.success) for r in batch.to_results()] == [("t0", False), ("t1", False)]
    assert len(m._comm.sent) == 1
    await _stop_senders(m)


@pytest.mark.asyncio
async def test_deleted_task_is_not_sent():
    m = _make_flush_master({"A": _ok()})
    idx = _queue_tasks(m, "A", "t0", "t1")
    m._scheduler.tasks.release(idx[:1])  # finished / deleted while its item waited
    _start_sender(m, "A")
    await _wait_until(lambda: m._comm.sent)
    ((_, msg),) = m._comm.sent
    assert _names(m, msg.uids()) == ["t1"]
    await _stop_senders(m)


def _result_piece(*names):
    return IResultBatch.from_results(
        [Result(uid=bytes(16), task_id=n, success=True) for n in names]
    )


def _start_result_sender(m, dest):
    outbox = asyncio.Queue()
    m._start_result_sender(dest, outbox)
    return outbox


async def _stop_result_senders(m):
    for sender in m._result_senders.values():
        await sender.close()


@pytest.mark.asyncio
async def test_result_sender_sends_everything_queued_as_one_message():
    gate = asyncio.Event()
    m = _make_flush_master({"parent": _gated(gate)})
    outbox = _start_result_sender(m, "parent")
    outbox.put_nowait(_result_piece("r0"))
    await _wait_until(lambda: len(m._comm.sent) == 1)  # first send out, held at the gate
    for name in ("r1", "r2", "r3"):
        outbox.put_nowait(_result_piece(name))
    await asyncio.sleep(0.05)
    assert len(m._comm.sent) == 1  # window 1: the rest wait for the slot
    gate.set()
    await _wait_until(lambda: len(m._comm.sent) == 2)
    second = m._comm.sent[1][1]
    assert [r.task_id for r in second.to_results()] == ["r1", "r2", "r3"]
    await asyncio.wait_for(outbox.join(), 1.0)  # every item delivered
    await _stop_result_senders(m)


@pytest.mark.asyncio
async def test_result_resent_as_same_object_and_counted_once_delivered():
    m = _make_flush_master({"client-x": _fail_then_ok(False)})
    outbox = _start_result_sender(m, "client-x")
    outbox.put_nowait(_result_piece("t0", "t1", "t2"))
    await asyncio.wait_for(outbox.join(), 2.0)
    assert len(m._comm.sent) == 2
    assert m._comm.sent[0][1] is m._comm.sent[1][1]  # same message_id: receiver can dedupe
    assert m._total_streamed == 3  # only the delivered send counts
    await _stop_result_senders(m)


@pytest.mark.asyncio
async def test_result_send_that_raised_is_resent_after_send_timeout():
    m = _make_flush_master({"parent": _fail_then_ok(RuntimeError("down"))}, send_timeout=0.3)
    outbox = _start_result_sender(m, "parent")
    outbox.put_nowait(_result_piece("t0"))
    await _wait_until(lambda: len(m._comm.sent) == 1)
    start = time.monotonic()
    await _wait_until(lambda: len(m._comm.sent) == 2)
    assert time.monotonic() - start >= 0.25
    await _stop_result_senders(m)


@pytest.mark.asyncio
async def test_flush_results_waits_for_delivery_and_is_bounded():
    gate = asyncio.Event()
    m = _make_flush_master(
        {"client-x": _gated(gate), "client-y": _gated(asyncio.Event())},
        send_retries=1,
        send_timeout=0.3,
    )
    for dest in ("client-x", "client-y"):
        _start_result_sender(m, dest).put_nowait(_result_piece("t"))
    asyncio.get_running_loop().call_later(0.1, gate.set)
    start = time.monotonic()
    await m._flush_results()  # x is delivered; y never is, so the wait gives up
    assert m._result_senders["client-x"].all_sent()
    assert not m._result_senders["client-y"].all_sent()
    assert 0.25 <= time.monotonic() - start < 2.0
    await _stop_result_senders(m)


@pytest.mark.asyncio
async def test_task_resend_dropped_after_child_torn_down():
    m = _make_flush_master({"A": _fail_then_ok(RuntimeError("down"))}, send_timeout=0.2)
    _start_sender(m, "A")
    _queue_tasks(m, "A", "t0")
    await _wait_until(lambda: len(m._comm.sent) == 1)
    # The child is torn down and reinstated before the resend timer fires: the old sender
    # is closed and the new process gets a new one.
    old = m._task_senders.pop("A")
    await old.close()
    m._start_task_sender("A")
    await asyncio.sleep(0.4)
    assert len(m._comm.sent) == 1  # the old message never reaches the new process
    assert m._task_senders["A"].inflight == 0  # and the new sender sent nothing
    await _stop_senders(m)


# ---------------------------------------------------------------------------
# Giving up on a child: it becomes FAILED, its tasks are requeued, and nothing waits on it
# ---------------------------------------------------------------------------


class _ChildInfo:
    secret_id = "s"


def _item(sender, msg):
    """``msg`` as the connection puts it on a comm queue: ``("data", [identity, *frames])``."""
    return ("data", [f"{sender}:secret".encode(), *msg.to_byte_array()])


class _RecoveryComm:
    """Just enough comm for recovery, teardown and child messages (``from_children``)."""

    def __init__(self):
        self.from_children = asyncio.Queue()
        self.sent = []

    hb_address = None

    def update_node_info(self, info):
        pass

    async def send_message_to_child(self, child_id, msg, retries=1):
        self.sent.append((child_id, msg))
        return True


async def _recovery_master(restart: bool, **config_kwargs):
    """A master with a real scheduler and two RUNNING children holding 6 tasks, and its
    child-message consumer running; no processes."""
    from ensemble_launcher.scheduler import AsyncChildrenScheduler

    config = LauncherConfig(
        policy_config=PolicyConfig(nlevels=1, nchildren=2),
        restart_children_on_failure=restart,
        **config_kwargs,
    )
    m = AsyncMaster("test", config)
    m.logger = logging.getLogger("test_recovery")
    m._comm = _RecoveryComm()
    node = NodeResourceList.from_config(SystemConfig(name="local", ncpus=4))
    sched = AsyncChildrenScheduler(
        m.logger, JobResource(resources=[node], nodes=[socket.gethostname()]), config,
        node_id="test",
    )  # fmt: skip
    tasks = [Task(task_id=f"t{i}", nnodes=1, ppn=1, executable="echo") for i in range(6)]
    await sched.queue(TaskUpdate.from_tasks(tasks))
    sched.create_children(level=0, node_id="test")
    sched.start()
    await sched._input.join()
    m._scheduler = sched
    # The child manager is only its two queues here: nothing is launched.
    m._childmanager = SimpleNamespace(launch_q=asyncio.Queue(), events=asyncio.Queue())
    for cid in sched.state.children:
        sched.transition(cid, ChildState.RUNNING)
        m.children[cid] = _ChildInfo()  # what _init_child registers
    m._child_message_task = asyncio.create_task(m._child_message_monitor())
    return m, sched


async def _close(m, sched):
    m._child_message_task.cancel()
    await asyncio.gather(m._child_message_task, return_exceptions=True)
    await sched.stop()


async def _survivor_finishes_and_stop_path_returns(m, sched, cid):
    """The surviving child finishes and sends Done; the stop path's wait must return."""
    sched.finish_tasks(sched.tasks.assigned_to(sched.state.children[cid].wid))
    m._comm.from_children.put_nowait(_item(cid, Done()))
    await asyncio.wait_for(m._wait_for_children_done(), timeout=5)


@pytest.mark.asyncio
async def test_child_reinstated_but_never_relaunched_is_failed_and_tasks_requeued():
    """Recovery reinstates the child (READY) and relaunches it, but every new process is
    reported dead (it never came up: the HB startup deadline). Past the retries it is FAILED,
    its tasks are on the other child, and the stop path doesn't wait on it."""
    m, sched = await _recovery_master(restart=True)
    (cid_a, a), (cid_b, b) = sched.state.children.items()
    held = set(sched.tasks.uids(sched.tasks.assigned_to(a.wid)))

    async def init_child(child_id, obj):  # registration only
        m.children[child_id] = _ChildInfo()

    m._init_child = init_child
    m._instantiate_children = lambda ids: {cid: object() for cid in ids}
    relaunches = []
    for _ in range(m._config.child_restart_retries + 1):
        await asyncio.wait_for(m._recover_child(cid_a, "never came up"), timeout=5)
        while not m._childmanager.launch_q.empty():
            relaunches += list(m._childmanager.launch_q.get_nowait())
    await sched._input.join()

    a = sched.state.children[cid_a]  # the reinstated record
    assert relaunches == [cid_a] * m._config.child_restart_retries
    assert a.state is ChildState.FAILED and not sched.tasks.count(a.wid) and not a.allocated
    assert held <= set(sched.tasks.uids(sched.tasks.assigned_to(b.wid)))
    assert not sched.tasks.count(UNASSIGNED) and sched.unplaced.empty()
    await _survivor_finishes_and_stop_path_returns(m, sched, cid_b)
    await _close(m, sched)


@pytest.mark.asyncio
async def test_dead_child_without_restarts_is_failed_and_stop_does_not_wait_for_its_done():
    m, sched = await _recovery_master(restart=False)
    (cid_a, a), (cid_b, b) = sched.state.children.items()
    held = set(sched.tasks.uids(sched.tasks.assigned_to(a.wid)))
    await asyncio.wait_for(m._recover_child(cid_a, None), timeout=5)
    await sched._input.join()

    assert a.state is ChildState.FAILED and not sched.tasks.count(a.wid)
    assert held <= set(sched.tasks.uids(sched.tasks.assigned_to(b.wid))) and sched.unplaced.empty()
    await _survivor_finishes_and_stop_path_returns(m, sched, cid_b)  # no Done from a: not needed
    await _close(m, sched)


@pytest.mark.asyncio
async def test_failed_send_to_failed_child_does_not_fail_requeued_tasks():
    """A TaskUpdate to a child that then failed comes back NACKed: its tasks were requeued on
    the other child, so none of them gets a failed result."""
    m, sched = await _recovery_master(restart=False)
    (cid_a, a), (cid_b, b) = sched.state.children.items()
    idx = sched.tasks.assigned_to(a.wid)
    msg = sched.tasks.build_update(idx)
    m._fail_tasks = lambda idx, reason: failed.extend(idx)
    failed = []
    sched.transition(cid_a, ChildState.FAILED, requeue=True)

    assert m._task_send_failed(cid_a, Outgoing(msg, idx), None) is False  # dropped
    assert failed == []
    await _close(m, sched)


@pytest.mark.asyncio
async def test_done_while_holding_tasks_fails_them_and_stop_does_not_wait():
    """Children send Done while still holding tasks (e.g. placed after they took Stop): each
    is marked SUCCESS anyway, what it held goes to unplaced (failed), and the stop path's wait
    returns."""
    m, sched = await _recovery_master(restart=False)
    held = {
        h for c in sched.state.children.values() for h in sched.tasks.assigned_to(c.wid).tolist()
    }
    assert held
    for cid in sched.state.children:
        m._comm.from_children.put_nowait(_item(cid, Done()))
    await asyncio.wait_for(m._wait_for_children_done(), timeout=5)

    assert all(
        c.state is ChildState.SUCCESS and not sched.tasks.count(c.wid)
        for c in sched.state.children.values()
    )
    unplaced = set()
    while not sched.unplaced.empty():
        unplaced.update(sched.unplaced.get_nowait().tolist())
    assert unplaced == held
    await _close(m, sched)


def _results_of(sched, child):
    uids = list(sched.tasks.uids(sched.tasks.assigned_to(child.wid)))
    assert uids
    return uids, IResultBatch.from_results(
        [Result(uid=u, task_id=u.hex(), data=None) for u in uids]
    )


def _forwarded(sched):
    out = []
    while not sched.parent_outbox.empty():
        out += list(sched.parent_outbox.get_nowait().uids())
    return set(out)


@pytest.mark.asyncio
@pytest.mark.parametrize("done_first", [False, True])
async def test_done_and_its_results_in_either_order(done_first):
    """No order is guaranteed: whichever of a child's results and its Done comes first, the
    child is SUCCESS only once both are in, its results are forwarded and nothing is failed."""
    m, sched = await _recovery_master(restart=False)
    cid, child = next(iter(sched.state.children.items()))
    uids, batch = _results_of(sched, child)
    done = Done(nresults=len(uids))
    first, second = (done, batch) if done_first else (batch, done)
    m._comm.from_children.put_nowait(_item(cid, first))
    await asyncio.sleep(0.05)
    assert child.state is ChildState.RUNNING  # one of the two is still missing
    m._comm.from_children.put_nowait(_item(cid, second))
    await asyncio.sleep(0.05)

    assert child.state is ChildState.SUCCESS
    assert sched.unplaced.empty()  # nothing it held was failed
    assert _forwarded(sched) == set(uids)
    await _close(m, sched)


@pytest.mark.asyncio
async def test_done_whose_results_never_arrive_finishes_after_the_timeout():
    """Results can be dropped: a child whose Done says 3 results it never delivered is SUCCESS
    send_retries * send_timeout after its Done, and what it held is failed."""
    m, sched = await _recovery_master(restart=False, send_retries=1, send_timeout=0.1)
    cid, child = next(iter(sched.state.children.items()))
    held = set(sched.tasks.assigned_to(child.wid).tolist())
    m._comm.from_children.put_nowait(_item(cid, Done(nresults=3)))
    await asyncio.sleep(0.05)
    assert child.state is ChildState.RUNNING
    await asyncio.sleep(0.2)

    assert child.state is ChildState.SUCCESS
    unplaced = set()
    while not sched.unplaced.empty():
        unplaced.update(sched.unplaced.get_nowait().tolist())
    assert unplaced == held
    await _close(m, sched)


@pytest.mark.asyncio
async def test_queued_task_requests_count_once_with_the_latest():
    m, sched = await _recovery_master(restart=False)
    cid = next(iter(sched.state.children))
    calls = []
    sched.request = lambda child_id, n: calls.append((child_id, n)) or 0
    for n in (1, 2, 3):
        m._comm.from_children.put_nowait(_item(cid, TaskRequest(ntasks=n)))
    await asyncio.sleep(0.05)
    assert calls == [(cid, 3)]
    m._comm.from_children.put_nowait(_item(cid, TaskRequest(ntasks=7)))
    await asyncio.sleep(0.05)
    assert calls == [(cid, 3), (cid, 7)]
    await _close(m, sched)


@pytest.mark.asyncio
async def test_child_consumer_serves_clients_and_drops_unknown_senders():
    """from_children carries everything the server receives: a ClusterClient's TaskUpdate
    is routed with the client's full id; a sender that is neither a child nor a client is
    dropped."""
    m, sched = await _recovery_master(restart=False)
    routed = []

    async def route(update, client_id=None):
        routed.append((update.ntasks, client_id))

    m._route_tasks = route
    update = TaskUpdate.from_tasks([Task(task_id="c0", nnodes=1, ppn=1, executable="echo")])
    m._comm.from_children.put_nowait(_item("client-abc", update))
    m._comm.from_children.put_nowait(_item("main.w9", Done(nresults=1)))  # not a child of ours
    await asyncio.sleep(0.05)
    assert routed == [(1, "client-abc:secret")]
    assert all(c.state is ChildState.RUNNING for c in sched.state.children.values())
    await _close(m, sched)


if __name__ == "__main__":
    # print("Testing Async Master with ProcessPool Executor for 1 task per core")
    # asyncio.run(test_async_master(nlevels=1, ntask_per_core=1))
    # print("Testing Async Master with ProcessPool Executor for 10 tasks per core")
    # asyncio.run(test_async_master(nlevels=1, ntask_per_core=10))
    print("Testing Async Master with MPI Executor")
    asyncio.run(test_async_mpi_master(nlevels=3))
