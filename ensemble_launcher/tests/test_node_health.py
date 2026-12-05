"""Head-node health check: excluding bad nodes from the cluster, the check itself, the HB
startup deadline, and how a master uses them at startup and when a child dies."""

import asyncio
import json
import logging
import multiprocessing
import os
import socket
import stat
import sys
import time

import pytest

from ensemble_launcher.comm.hb import HeartBeatProcess
from ensemble_launcher.comm.messages import Done, Ready, TaskUpdate
from ensemble_launcher.config import LauncherConfig, PolicyConfig, SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.orchestrator import AsyncMaster, node_check
from ensemble_launcher.orchestrator import async_master as async_master_mod
from ensemble_launcher.orchestrator.node_health import probe_nodes
from ensemble_launcher.scheduler import AsyncChildrenScheduler, ChildState, SchedulerState
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

pytestmark = pytest.mark.core

NODES = ["n0", "n1", "n2", "n3"]


def _cluster(names=NODES, ncpus=4) -> JobResource:
    node = NodeResourceList.from_config(SystemConfig(name="x", ncpus=ncpus))
    return JobResource(resources=[node] * len(names), nodes=list(names))


def _scheduler(nchildren=2, names=NODES, **cfg):
    config = LauncherConfig(policy_config=PolicyConfig(nlevels=1, nchildren=nchildren), **cfg)
    return config, AsyncChildrenScheduler(
        logging.getLogger("test_node_health"), _cluster(names), config, node_id="test"
    )


# ---------------------------------------------------------------------------
# Excluding nodes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_excluded_node_is_never_placed_and_never_comes_back():
    _, sched = _scheduler()
    cluster = sched.cluster
    ok, held = cluster.allocate(JobResource(resources=[NodeResourceList(cpus=(0, 1))], nodes=["n1"]))
    assert ok
    assert sched.exclude_nodes(["n1", "n1", "nope"]) == ["n1"]
    assert sched.excluded_nodes == {"n1"}
    assert "n1" not in cluster.nodes.nodes
    assert cluster.free_cpus == 12  # n1's free CPUs were taken too
    # Named and first-fit requests both avoid it.
    ok, _ = cluster.allocate(JobResource(resources=[NodeResourceList(cpus=(2,))], nodes=["n1"]))
    assert not ok
    cluster.deallocate(held)  # what was allocated on it is dropped, not handed out
    assert cluster.free_cpus == 12 and "n1" not in cluster.nodes.nodes
    from ensemble_launcher.scheduler.resource import NodeResourceCount

    ok, got = cluster.allocate(JobResource(resources=[NodeResourceCount(ncpus=4)] * 3))
    assert ok and "n1" not in got.nodes
    ok, _ = cluster.allocate(JobResource(resources=[NodeResourceCount(ncpus=1)]))
    assert not ok


@pytest.mark.asyncio
async def test_excluded_nodes_are_not_checkpointed():
    """A restarted master starts clean and checks its nodes again."""
    _, sched = _scheduler()
    sched.create_children(level=0, node_id="test")
    sched.exclude_nodes(["n3"])
    raw = sched.get_state()
    assert "n3" not in json.loads(raw)["nodes"]["nodes"]  # the free view leaves it out...
    _, fresh = _scheduler()
    fresh.set_state(SchedulerState.from_json(raw))
    assert not fresh.excluded_nodes  # ...but nothing marks it bad after a restart


@pytest.mark.asyncio
async def test_reinstate_without_bad_head_keeps_id_wid_and_tasks():
    _, sched = _scheduler()
    tasks = [Task(task_id=f"t{i}", nnodes=1, ppn=1, executable="true") for i in range(6)]
    await sched.queue(TaskUpdate.from_tasks(tasks))
    sched.create_children(level=0, node_id="test")
    sched.start()
    await sched._input.join()
    cid, child = next(iter(sched.state.children.items()))
    assert child.job_resource.nodes == ["n0", "n1"]
    held = sched.tasks.assigned_to(child.wid).tolist()
    sched.exclude_nodes(["n0"])
    removed = sched.remove_child(cid)
    jr = removed.job_resource
    removed.job_resource = JobResource(resources=jr.resources[1:], nodes=jr.nodes[1:])
    assert sched.reinstate_child(removed)
    child = sched.state.children[cid]
    assert child.job_resource.nodes == ["n1"] and child.state is ChildState.READY
    assert sched.tasks.assigned_to(child.wid).tolist() == held
    await sched.stop()


# ---------------------------------------------------------------------------
# The check script and the probe
# ---------------------------------------------------------------------------


def _run_check(capsys, *argv):
    rc = node_check.main(list(argv))
    return rc, json.loads(capsys.readouterr().out.strip())


def test_check_script_passes_on_a_healthy_node(capsys):
    srv = socket.create_server(("127.0.0.1", 0))
    try:
        addr = f"127.0.0.1:{srv.getsockname()[1]}"
        rc, report = _run_check(capsys, addr, "30", "0.0", "json,socket")
    finally:
        srv.close()
    assert rc == 0 and report["ok"] and report["failed"] == {}


def test_check_script_names_each_failed_check(capsys):
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.close()  # nobody listens there now
    rc, report = _run_check(capsys, f"127.0.0.1:{port}", "30", "0.0", "json,no_such_module_xyz")
    assert rc == 1 and not report["ok"]
    assert set(report["failed"]) == {"import", "connect"}

    rc, report = _run_check(capsys, "-", "0", "0.0", "json")  # any import is too slow
    assert rc == 1 and "slow" in report["failed"]["import"]

    if os.path.exists("/proc/meminfo"):
        rc, report = _run_check(capsys, "-", "30", "1.1", "json")
        assert rc == 1 and "memory" in report["failed"]


@pytest.fixture
def fake_ssh(tmp_path):
    """A stand-in for ssh: `fake_ssh <host> <command>` runs the command here, except that
    host `slow` hangs and host `dead` can't be reached."""
    script = tmp_path / "fake_ssh"
    script.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  slow) sleep 30 ;;\n"
        "  dead) echo 'ssh: connect to host dead: No route to host' >&2; exit 255 ;;\n"
        'esac\n'
        'exec sh -c "$2"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return [str(script), "{host}", "{command}"]


@pytest.mark.asyncio
async def test_probe_finds_slow_and_dead_nodes(fake_ssh):
    srv = socket.create_server(("127.0.0.1", 0))
    try:
        start = time.monotonic()
        bad = await probe_nodes(
            ["good1", "slow", "dead", "good2", "localhost"],
            address=f"127.0.0.1:{srv.getsockname()[1]}",
            timeout=3.0,
            cmd_template=fake_ssh,
            max_concurrent=2,
            min_mem_frac=0.0,
            modules="json",
        )
        took = time.monotonic() - start
    finally:
        srv.close()
    assert set(bad) == {"slow", "dead"}
    assert "no answer" in bad["slow"] and "No route" in bad["dead"]
    assert took < 10  # bounded by the timeout, not the hang


@pytest.mark.asyncio
async def test_probe_reports_the_failed_check(fake_ssh):
    bad = await probe_nodes(
        ["n9"], address=None, timeout=10, cmd_template=fake_ssh, min_mem_frac=0.0,
        modules="no_such_module_xyz",
    )  # fmt: skip
    assert "import" in bad["n9"]


# ---------------------------------------------------------------------------
# HB process: startup deadline and generations
# ---------------------------------------------------------------------------


def _hb(startup_timeout):
    q = multiprocessing.Queue()
    hb = HeartBeatProcess(
        node_id="m", secret_id="s", parent_id=None, hb_parent_conn=None, hb_server_conns=[],
        heartbeat_interval=0.1, heartbeat_dead_threshold=1.0, control_queue=None,
        notify_queue=q, child_startup_timeout=startup_timeout,
        initial_generations={"c": 7},
    )  # fmt: skip
    hb.logger = logging.getLogger("hb")
    return hb, q


def test_child_that_never_pings_is_declared_dead_once_after_deadline():
    hb, q = _hb(startup_timeout=5.0)
    hb._children["c"] = None
    hb._registered["c"] = 100.0
    hb._check_startup_deadline("c", 104.0)
    assert q.empty()
    hb._check_startup_deadline("c", 106.0)
    assert q.get(timeout=1) == ("dead_child", "c", 7)
    hb._check_startup_deadline("c", 200.0)  # reported once
    time.sleep(0.1)
    assert q.empty()


def test_no_startup_deadline_waits_forever():
    hb, q = _hb(startup_timeout=None)
    hb._registered["c"] = 0.0
    hb._check_startup_deadline("c", 1e9)
    time.sleep(0.1)
    assert q.empty()


# ---------------------------------------------------------------------------
# The master: startup and recovery
# ---------------------------------------------------------------------------


class _Comm:
    hb_address = "127.0.0.1:1"

    def __init__(self):
        self.events = {}
        self.sent = []

    def child_dead_event(self, child_id):
        return self.events.setdefault(child_id, asyncio.Event())

    def update_node_info(self, info):
        pass

    async def send_message_to_child(self, child_id, msg, retries=1):
        self.sent.append((child_id, msg))
        return True

    async def recv_message_from_child(self, cls, child_id, block=False, timeout=None):
        await asyncio.Event().wait()


class _ChildInfo:
    secret_id = "s"


@pytest.fixture
def probes(monkeypatch):
    """Record every probe and answer with the nodes in ``probes.bad``."""

    class P:
        bad = set()
        calls = []

    async def fake_probe(nodes, **kw):
        P.calls.append(sorted(nodes))
        return {n: "bad" for n in nodes if n in P.bad}

    monkeypatch.setattr(async_master_mod, "probe_nodes", fake_probe)
    P.calls = []
    P.bad = set()
    return P


async def _master(health=True, ntasks=6, **cfg):
    """A master with a real scheduler, two RUNNING children of two nodes each (n0,n1 and
    n2,n3) holding the tasks, and no processes. Relaunching is faked: `relaunched` lists
    the children relaunched, which come up RUNNING."""
    config, sched = _scheduler(node_health_check=health, **cfg)
    m = AsyncMaster("test", config)
    m.logger = logging.getLogger("test_node_health")
    m._comm = _Comm()
    tasks = [Task(task_id=f"t{i}", nnodes=1, ppn=1, executable="true") for i in range(ntasks)]
    await sched.queue(TaskUpdate.from_tasks(tasks))
    sched.create_children(level=0, node_id="test")
    sched.start()
    await sched._input.join()
    m._scheduler = sched
    for cid in sched.state.children:
        sched.transition(cid, ChildState.RUNNING)
        m.children[cid] = _ChildInfo()
    m.relaunched = []

    async def init_child(cid, obj):
        m.children[cid] = _ChildInfo()
        m._comm.events.pop(cid, None)  # a new process gets a new event

    async def launch_and_sync(names):
        for cid in names:
            m.relaunched.append((cid, list(sched.state.children[cid].job_resource.nodes)))
            sched.transition(cid, ChildState.RUNNING)
        return [None] * len(names)

    m._init_child = init_child
    m._launch_and_sync_children = launch_and_sync
    m._instantiate_children = lambda ids: {cid: object() for cid in ids}
    return m, sched


async def _die(m, cid):
    m._comm.child_dead_event(cid).set()
    await asyncio.wait_for(m._child_liveness_monitor(cid), timeout=5)


@pytest.mark.asyncio
async def test_dead_child_on_healthy_head_comes_back_on_the_same_nodes(probes):
    m, sched = await _master()
    cid = "test.w0"
    await _die(m, cid)
    assert probes.calls == [["n0"]]
    assert m.relaunched == [(cid, ["n0", "n1"])]
    assert (cid, Ready) in [(c, type(msg)) for c, msg in m._comm.sent]
    assert not sched.excluded_nodes
    await sched.stop()


@pytest.mark.asyncio
async def test_dead_child_on_bad_head_comes_back_without_it(probes):
    m, sched = await _master()
    cid = "test.w0"
    child = sched.state.children[cid]
    held = sched.tasks.assigned_to(child.wid).tolist()
    probes.bad = {"n0"}
    await _die(m, cid)
    child = sched.state.children[cid]
    assert m.relaunched == [(cid, ["n1"])]
    assert child.state is ChildState.RUNNING
    assert sched.tasks.assigned_to(child.wid).tolist() == held  # same wid, same tasks
    assert sched.excluded_nodes == {"n0"} and "n0" not in sched.cluster.nodes.nodes
    await sched.stop()


@pytest.mark.asyncio
async def test_dead_child_whose_only_node_is_bad_is_given_up_at_once(probes):
    m, sched = await _master()
    cid = "test.w0"
    probes.bad = {"n0"}
    await _die(m, cid)  # first death: n0 dropped, back on n1
    probes.bad = {"n1"}
    await _die(m, cid)  # n1 bad too: nothing left
    child = sched.state.children[cid]
    await sched._input.join()
    assert child.state is ChildState.FAILED and not sched.tasks.count(child.wid)
    other = sched.state.children["test.w1"]
    assert sched.tasks.count(other.wid) == 6  # all requeued on the survivor
    assert m.relaunched == [(cid, ["n1"])]
    assert sched.excluded_nodes == {"n0", "n1"}
    await sched.stop()


@pytest.mark.asyncio
async def test_health_check_off_by_default(probes):
    m, sched = await _master(health=False)
    assert LauncherConfig().node_health_check is False
    await _die(m, "test.w0")
    assert probes.calls == [] and m.relaunched == [("test.w0", ["n0", "n1"])]
    await sched.stop()


@pytest.mark.asyncio
async def test_startup_moves_children_off_bad_heads(probes):
    config, sched = _scheduler(nchildren=2, node_health_check=True)
    m = AsyncMaster("test", config)
    m.logger = logging.getLogger("test_node_health")
    m._comm = _Comm()
    m._scheduler = sched
    sched.create_children(level=0, node_id="test")
    probes.bad = {"n0", "n1"}
    await m._check_child_heads()
    # w0 lost n0, then n1 (its next head): dropped. w1 (n2, n3) kept.
    assert list(sched.state.children) == ["test.w1"]
    assert sched.state.children["test.w1"].job_resource.nodes == ["n2", "n3"]
    assert sched.excluded_nodes == {"n0", "n1"}
    assert probes.calls == [["n0", "n2"], ["n1"]]


@pytest.mark.asyncio
async def test_startup_check_is_skipped_when_off(probes):
    config, sched = _scheduler(nchildren=2)
    m = AsyncMaster("test", config)
    m._scheduler = sched
    sched.create_children(level=0, node_id="test")
    await m._check_child_heads()
    assert probes.calls == [] and len(sched.state.children) == 2
