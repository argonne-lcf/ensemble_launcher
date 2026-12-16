import asyncio
import logging
import multiprocessing as mp
import os
import socket
import uuid

import pytest
from actor_fixtures import WorkPrivateActor

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.config import LauncherConfig, MPIConfig, SystemConfig
from ensemble_launcher.ensemble.actor import ActorCallError, ActorLost, PrivateActor, action
from ensemble_launcher.ensemble.actor_pool import ActorPool, AutoscaleConfig
from ensemble_launcher.orchestrator import AsyncWorker, ClusterClient
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

pytestmark = pytest.mark.core


class AddPrivateActor(PrivateActor):
    @action
    def add(self, a, b):
        return a + b


# ---------------------------------------------------------------------------
# Unit tests (no cluster needed)
# ---------------------------------------------------------------------------


def test_actor_pool_construction():
    transport = transport_registry.get("zmq")["transport"]()
    _, client = transport.create_child_pipe("pool-parent", "secret", "pool", "secret")

    pool = ActorPool(
        name="pool",
        client_conn=client,
        actor_class=AddPrivateActor,
        autoscale=AutoscaleConfig(min_actors=3, max_actors=3),
        actor_kwargs={},
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir="/tmp/test_ckpt",
    )

    assert pool._autoscale.min_actors == 3
    assert pool._actor_class is AddPrivateActor
    assert pool._actor_kwargs == {}
    assert pool._task_kwargs == {"nnodes": 1, "ppn": 1}
    assert pool._child_handle is None
    assert pool._members == {}


def test_actor_pool_has_actions():
    for name in ("get_status", "add_actors", "remove_actors", "call_all"):
        assert name in ActorPool.__actions__
    assert "stop" in ActorPool.__actions__


def test_actor_pool_create_task():
    transport = transport_registry.get("zmq")["transport"]()
    _, client = transport.create_child_pipe("pool-parent3", "secret", "pool3", "secret")

    pool = ActorPool(
        name="pool3",
        client_conn=client,
        actor_class=AddPrivateActor,
        autoscale=AutoscaleConfig(min_actors=2, max_actors=2),
        actor_kwargs={},
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir="/tmp/test_ckpt",
    )

    task = pool.create_task(task_id="pool-task", nnodes=1, ppn=1)
    assert task.task_id == "pool-task"
    assert task.nnodes == 1
    assert task.ppn == 1
    assert task.executable is pool


# ---------------------------------------------------------------------------
# Helpers for cluster integration tests
# ---------------------------------------------------------------------------


def _start_cluster(ckpt_dir, ncpus=12):
    nodes = [socket.gethostname()]
    sys_info = NodeResourceList.from_config(
        SystemConfig(name="local", ncpus=ncpus, cpus=list(range(1, ncpus + 1)))
    )
    job_resource = JobResource(resources=[sys_info], nodes=nodes)
    w = AsyncWorker(
        "test",
        LauncherConfig(
            task_executor_name="async_processpool",
            comm_name="async_zmq",
            report_interval=100.0,
            log_level=logging.INFO,
            cluster=True,
            checkpoint_dir=ckpt_dir,
            return_stdout=True,
            worker_logs=True,
            master_logs=True,
            mpi_config=MPIConfig(flavor="test"),
            task_flush_interval=0.5,
            result_flush_interval=0.5,
        ),
        job_resource,
    )
    process = mp.Process(target=w.create_an_event_loop)
    process.start()
    return process


# ---------------------------------------------------------------------------
# Cluster integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_actor_pool_get_status():
    ckpt_dir = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    process = _start_cluster(ckpt_dir)

    transport = transport_registry.get("zmq")["transport"]()
    pool_secret = "pool_secret_info"
    server, client = transport.create_child_pipe(
        "pool_parent_info", pool_secret, "pool_info", pool_secret
    )

    pool = ActorPool(
        name="pool_info",
        client_conn=client,
        actor_class=AddPrivateActor,
        autoscale=AutoscaleConfig(min_actors=2, max_actors=2),
        actor_kwargs={},
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir=ckpt_dir,
    )
    pool_task = pool.create_task(task_id="pool-info-task", nnodes=1, ppn=1)

    cluster_client = ClusterClient(node_id="test", checkpoint_dir=ckpt_dir)
    cluster_client.start()
    cluster_client.submit(pool_task)

    handle = ActorPool.create_handle(server, default_target_id=f"pool_info:{pool_secret}")
    await handle.open()
    await handle.wait_for_ready(expected=1)

    status = await asyncio.wait_for(handle.get_status(), timeout=30.0)
    assert status == {
        "ready": ["pool_info-child-0", "pool_info-child-1"],
        "starting": [],
        "retiring": [],
        "lost": {},
    }

    await asyncio.wait_for(handle.stop(), timeout=30.0)
    await handle.close()
    cluster_client.teardown()
    process.terminate()
    process.join(timeout=10.0)


# ---------------------------------------------------------------------------
# A pool handle looks like the wrapped actor; autoscaling
# ---------------------------------------------------------------------------


async def _start_pool(name, ckpt_dir, autoscale=None, **pool_kwargs):
    """Submit a pool of WorkPrivateActors to the cluster and open a handle that has the
    wrapped actor's actions."""
    transport = transport_registry.get("zmq")["transport"]()
    secret = f"{name}_secret"
    server, client = transport.create_child_pipe(f"{name}_parent", secret, name, secret)
    pool = ActorPool(
        name=name,
        client_conn=client,
        actor_class=WorkPrivateActor,
        actor_kwargs={},
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir=ckpt_dir,
        autoscale=autoscale,
        **pool_kwargs,
    )
    cluster_client = ClusterClient(node_id="test", checkpoint_dir=ckpt_dir)
    cluster_client.start()
    cluster_client.submit(pool.create_task(task_id=f"{name}-task", nnodes=1, ppn=1))
    handle = ActorPool.create_handle(
        server, default_target_id=f"{name}:{secret}", actor_class=WorkPrivateActor
    )
    await handle.open()
    await asyncio.wait_for(handle.wait_for_ready(expected=1), timeout=60.0)
    return handle, cluster_client


async def _stop_pool(handle, cluster_client, process):
    try:
        await asyncio.wait_for(handle.stop(), timeout=60.0)
    finally:
        await handle.close()
        cluster_client.teardown()
        process.terminate()
        process.join(timeout=10.0)


async def _ready_names(handle):
    return (await asyncio.wait_for(handle.get_status(), timeout=10.0))["ready"]


async def _ready_count(handle):
    return len(await _ready_names(handle))


async def _wait_for_size(handle, n, timeout):
    """Wait until ``n`` actors are ready and none is starting or retiring."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    status = None
    while loop.time() < deadline:
        status = await asyncio.wait_for(handle.get_status(), timeout=10.0)
        if len(status["ready"]) == n and not status["starting"] and not status["retiring"]:
            return
        await asyncio.sleep(0.2)
    raise AssertionError(f"pool status {status}, wanted {n} ready")


@pytest.mark.asyncio
async def test_actor_pool_handle_looks_like_the_actor():
    ckpt_dir = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    process = _start_cluster(ckpt_dir)
    handle, cc = await _start_pool(
        "pool_mirror", ckpt_dir, autoscale=AutoscaleConfig(min_actors=2, max_actors=2)
    )
    try:
        assert await asyncio.wait_for(handle.add(3, 4), timeout=30.0) == 7
        results = await asyncio.wait_for(
            asyncio.gather(*(handle.add(i, i) for i in range(6))), timeout=30.0
        )
        assert results == [2 * i for i in range(6)]
        with pytest.raises(ActorCallError) as info:
            await asyncio.wait_for(handle.fail("nope"), timeout=30.0)
        assert info.value.info["type"] == "ValueError"
        assert await asyncio.wait_for(handle.add(1, 1), timeout=30.0) == 2
    finally:
        await _stop_pool(handle, cc, process)


@pytest.mark.asyncio
async def test_actor_pool_scales_up_and_down():
    ckpt_dir = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    process = _start_cluster(ckpt_dir)
    autoscale = AutoscaleConfig(
        min_actors=1, max_actors=3, max_inflight_per_actor=1, idle_timeout=1.0
    )
    handle, cc = await _start_pool("pool_scale", ckpt_dir, autoscale=autoscale)
    try:
        assert await _ready_count(handle) == 1

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        results = await asyncio.wait_for(
            asyncio.gather(*(handle.slow(3.0) for _ in range(3))), timeout=60.0
        )
        elapsed = loop.time() - t0
        assert results == [3.0, 3.0, 3.0]
        # One actor would take 9 s; three run them side by side (plus their startup).
        assert elapsed < 8.0, elapsed
        assert await _ready_count(handle) == 3

        # Idle past idle_timeout: back to min_actors.
        await _wait_for_size(handle, 1, timeout=15.0)
        # Manual resizing is for mode="manual" only.
        with pytest.raises(ActorCallError):
            await asyncio.wait_for(handle.add_actors(1), timeout=10.0)
        assert await asyncio.wait_for(handle.add(2, 2), timeout=30.0) == 4
    finally:
        await _stop_pool(handle, cc, process)


@pytest.mark.asyncio
async def test_actor_pool_replaces_a_lost_child():
    # A child whose loop stops answering heartbeats is lost. (A child that kills its own
    # process can't be used here: the worker's ProcessPoolExecutor then breaks and takes
    # every pool process with it, the ActorPool's included.)
    ckpt_dir = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    process = _start_cluster(ckpt_dir)
    autoscale = AutoscaleConfig(min_actors=1, max_actors=2, idle_timeout=60.0)
    handle, cc = await _start_pool(
        "pool_dead",
        ckpt_dir,
        autoscale=autoscale,
        heartbeat_interval=0.2,
        heartbeat_timeout=2.0,
        child_orphan_timeout=3.0,
    )
    try:
        before = await _ready_names(handle)
        with pytest.raises(ActorLost):
            await asyncio.wait_for(handle.freeze(8.0), timeout=15.0)
        await _wait_for_size(handle, 1, timeout=30.0)
        after = await _ready_names(handle)
        assert set(after).isdisjoint(before)
        lost = (await asyncio.wait_for(handle.get_status(), timeout=10.0))["lost"]
        assert list(lost) == before and "no heartbeat" in lost[before[0]]
        assert await asyncio.wait_for(handle.add(5, 5), timeout=30.0) == 10
    finally:
        await _stop_pool(handle, cc, process)


@pytest.mark.asyncio
async def test_actor_pool_manual_mode():
    ckpt_dir = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    process = _start_cluster(ckpt_dir)
    # idle_timeout is tiny: manual mode must still never retire idle actors.
    autoscale = AutoscaleConfig(mode="manual", min_actors=1, max_actors=3, idle_timeout=0.1)
    handle, cc = await _start_pool("pool_manual", ckpt_dir, autoscale=autoscale)
    try:
        first = await asyncio.wait_for(handle.call_all("add", (1, 1)), timeout=30.0)
        assert list(first.values()) == [2]

        status = await asyncio.wait_for(handle.add_actors(2), timeout=10.0)
        assert len(status["starting"]) == 2
        await _wait_for_size(handle, 3, timeout=30.0)
        await asyncio.sleep(2.0)  # idle, but kept
        assert await _ready_count(handle) == 3

        everyone = await asyncio.wait_for(handle.call_all("add", (2, 3)), timeout=30.0)
        assert len(everyone) == 3 and set(everyone.values()) == {5}
        assert first.keys() <= everyone.keys()

        # Capped at max_actors.
        status = await asyncio.wait_for(handle.add_actors(5), timeout=10.0)
        assert status["starting"] == [] and len(status["ready"]) == 3

        status = await asyncio.wait_for(handle.remove_actors(1), timeout=10.0)
        assert len(status["retiring"]) == 1
        await _wait_for_size(handle, 2, timeout=30.0)
        # Newest first: the first actor stays.
        assert first.keys() <= set(await _ready_names(handle))

        # Floored at min_actors.
        status = await asyncio.wait_for(handle.remove_actors(10), timeout=10.0)
        assert len(status["retiring"]) == 1
        await _wait_for_size(handle, 1, timeout=30.0)
        assert (await asyncio.wait_for(handle.get_status(), timeout=10.0))["lost"] == {}
        assert await asyncio.wait_for(handle.add(4, 4), timeout=30.0) == 8
    finally:
        await _stop_pool(handle, cc, process)
