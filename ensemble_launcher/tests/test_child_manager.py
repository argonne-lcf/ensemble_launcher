"""Unit tests for orchestrator.child_manager.ChildManager: a fake comm and a fake executor,
no processes."""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from ensemble_launcher.comm.messages import NodeUpdate
from ensemble_launcher.config import LauncherConfig, PolicyConfig
from ensemble_launcher.orchestrator.child_manager import ChildEvent, ChildManager, _Proc
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

pytestmark = pytest.mark.core

LOG = logging.getLogger("test_child_manager")


class FakeComm:
    """Heartbeat sync answers ``hb_ok``; sends answer from ``send_results`` (then True)."""

    def __init__(self, hb_ok=True, send_results=()):
        self.dead = {}
        self.hb_ok = hb_ok
        self.send_results = list(send_results)
        self.sent = []

    def child_dead_event(self, child_id):
        return self.dead.setdefault(child_id, asyncio.Event())

    async def sync_heartbeat_with_child(self, child_id):
        if not self.hb_ok:
            await self.dead[child_id].wait()
        return self.hb_ok

    async def send_message_to_child(self, child_id, msg, retries=1):
        self.sent.append((child_id, msg))
        return self.send_results.pop(0) if self.send_results else True

    async def create_child_pipe(self, child_id, child_secret_id):
        return "data", "hb"


class FakeExecutor:
    tmp_dir = "/tmp/fake"

    def __init__(self):
        self.files = {}
        self.submits = []  # (req, cmd, mpi_kwargs)
        self.futures = []

    async def write_file_to_nodes(self, path, content, nodes):
        self.files[path] = json.loads(content)
        return True

    def submit(self, req, cmd, env=None, mpi_kwargs=None):
        fut = asyncio.get_running_loop().create_future()
        self.submits.append((req, cmd, mpi_kwargs))
        self.futures.append(fut)
        return fut

    async def ashutdown(self, timeout=None):
        pass


def _child(cid, host, ncpus=4):
    nodes = JobResource(resources=[NodeResourceList(cpus=list(range(ncpus)))], nodes=[host])
    return SimpleNamespace(
        init_nodes=nodes,
        info=lambda: SimpleNamespace(node_id=cid, secret_id="s"),
        asdict=lambda: {"node_id": cid},
        create_an_event_loop=lambda: None,
    )


def _manager(comm=None, mpi=False, head="master-host", **cfg):
    config = LauncherConfig(
        policy_config=PolicyConfig(nlevels=1, nchildren=2),
        child_executor_name="async_processpool",
        send_timeout=0.01,
        **cfg,
    )
    nodes = JobResource(resources=[NodeResourceList(cpus=[0, 1])], nodes=[head])
    cm = ChildManager("m", head, config, comm or FakeComm(), nodes, LOG)
    cm.executor = FakeExecutor()
    if mpi:
        cm._config = config.model_copy(update={"child_executor_name": "async_mpi"})
    return cm


async def _event(cm, timeout=2.0):
    return await asyncio.wait_for(cm.events.get(), timeout)


# ---------------------------------------------------------------- _up


@pytest.mark.asyncio
async def test_up_after_heartbeat_and_node_update_then_dead_with_the_error():
    comm = FakeComm()
    cm = _manager(comm)
    obj = _child("c", "h1")
    cm._procs["c"] = proc = _Proc(obj)
    proc.future = asyncio.get_running_loop().create_future()
    proc.task = asyncio.create_task(cm._up("c"))
    assert await _event(cm) == ChildEvent("c", True)
    ((cid, msg),) = comm.sent
    assert cid == "c" and isinstance(msg, NodeUpdate) and msg.nodes is obj.init_nodes
    proc.future.set_exception(RuntimeError("boom"))
    comm.dead["c"].set()
    assert await _event(cm) == ChildEvent("c", False, "boom")
    assert "c" not in cm._procs


@pytest.mark.asyncio
async def test_undelivered_node_update_is_retried():
    comm = FakeComm(send_results=[False, False])
    cm = _manager(comm)
    cm._procs["c"] = _Proc(_child("c", "h1"))
    task = asyncio.create_task(cm._up("c"))
    assert await _event(cm) == ChildEvent("c", True)
    assert len(comm.sent) == 3
    task.cancel()


@pytest.mark.asyncio
async def test_never_pinged_is_reported_dead_and_its_process_cancelled():
    comm = FakeComm(hb_ok=False)
    cm = _manager(comm)
    cm._procs["c"] = proc = _Proc(_child("c", "h1"))
    proc.future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(cm._up("c"))
    await asyncio.sleep(0.01)
    comm.dead["c"].set()  # the HB startup deadline
    assert await _event(cm) == ChildEvent("c", False)
    assert proc.future.cancelled() and comm.sent == []
    await task


@pytest.mark.asyncio
async def test_dead_during_node_update_retries_is_reported_dead():
    comm = FakeComm(send_results=[False] * 1000)
    cm = _manager(comm)
    cm._procs["c"] = _Proc(_child("c", "h1"))
    task = asyncio.create_task(cm._up("c"))
    await asyncio.sleep(0.05)
    comm.dead["c"].set()
    assert await _event(cm) == ChildEvent("c", False)
    await task


# ---------------------------------------------------------------- the loop


@pytest.mark.asyncio
async def test_batch_gets_pipes_a_process_each_and_is_reported():
    comm = FakeComm()
    cm = _manager(comm)
    a, b = _child("a", "h1"), _child("b", "h2")
    cm.start()
    cm.launch_q.put_nowait({"a": a, "b": b})
    events = {await _event(cm), await _event(cm)}
    assert events == {ChildEvent("a", True), ChildEvent("b", True)}
    assert a.parent_data_conn == "data" and a.parent_hb_conn == "hb"
    assert len(cm.executor.submits) == 2  # one process each, no mpiexec
    await cm.close()


@pytest.mark.asyncio
async def test_launch_error_still_watches_the_children():
    comm = FakeComm(hb_ok=False)
    cm = _manager(comm)

    def fail(*a, **k):
        raise RuntimeError("no launch")

    cm.executor.submit = fail
    cm.start()
    cm.launch_q.put_nowait({"a": _child("a", "h1")})
    await asyncio.sleep(0.05)
    assert "a" in cm._procs and cm._procs["a"].task is not None
    comm.dead["a"].set()
    assert await _event(cm) == ChildEvent("a", False)
    await cm.close()


@pytest.mark.asyncio
async def test_close_cancels_everything_and_reports_nothing():
    comm = FakeComm(hb_ok=False)  # never comes up
    cm = _manager(comm)
    cm.start()
    cm.launch_q.put_nowait({"a": _child("a", "h1")})
    await asyncio.sleep(0.05)
    fut = cm._procs["a"].future
    await cm.close()
    assert fut.cancelled() and cm._procs == {} and cm.events.empty()


# ---------------------------------------------------------------- mpiexec groups


async def _launch(cm, children):
    batch = {c.info().node_id: c for c in children}
    for cid, obj in batch.items():
        cm._procs[cid] = _Proc(obj)
    await cm._launch_children(batch)
    files = list(cm.executor.files.values())
    return [(len(req.nodes), f) for (req, _, _), f in zip(cm.executor.submits, files)]


@pytest.mark.asyncio
async def test_equal_children_share_one_mpiexec_one_rank_each():
    cm = _manager(mpi=True)
    groups = await _launch(cm, [_child("a", "h1"), _child("b", "h2")])
    assert groups == [(2, {"h1": [{"node_id": "a"}], "h2": [{"node_id": "b"}]})]
    assert cm._procs["a"].future is cm._procs["b"].future


@pytest.mark.asyncio
async def test_two_children_on_one_host_are_ranks_0_and_1():
    cm = _manager(mpi=True)
    groups = await _launch(cm, [_child("a", "h1"), _child("b", "h1")])
    assert groups == [(2, {"h1": [{"node_id": "a"}, {"node_id": "b"}]})]


@pytest.mark.asyncio
async def test_child_on_the_masters_head_is_launched_alone():
    cm = _manager(mpi=True, head="h1")
    groups = await _launch(cm, [_child("a", "h1"), _child("b", "h2"), _child("c", "h3")])
    assert sorted(groups, key=lambda g: g[0]) == [
        (1, {"h1": [{"node_id": "a"}]}),
        (2, {"h2": [{"node_id": "b"}], "h3": [{"node_id": "c"}]}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("seq, ncpus_b, ngroups", [(True, 4, 2), (None, 2, 2), (False, 2, 1)])
async def test_one_by_one_when_sequential_or_unequal(seq, ncpus_b, ngroups):
    cm = _manager(mpi=True, sequential_child_launch=seq)
    groups = await _launch(cm, [_child("a", "h1"), _child("b", "h2", ncpus=ncpus_b)])
    assert len(groups) == ngroups
