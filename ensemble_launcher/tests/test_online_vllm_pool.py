"""OnlineVLLMPool's router and weight staging, with EchoHTTPActor standing in for vLLM
servers (no GPU) and StagingPoolForTest recording the copies (no rsync, no MPI)."""

import asyncio
import json
import os
import uuid

import pytest
from actor_fixtures import EchoHTTPActor, WorkActor
from test_actor_pool import _ready_count, _start_cluster, _wait_for_size

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.ensemble.actor_pool import AutoscaleConfig
from ensemble_launcher.inference import OnlineVLLMPool
from ensemble_launcher.orchestrator import ClusterClient

aiohttp = pytest.importorskip("aiohttp")  # the `inference` extra
URL = pytest.importorskip("yarl").URL
StagingPoolForTest = pytest.importorskip("vllm_pool_fixtures").StagingPoolForTest

SHARED = "/shared/hf_cache"  # the children's own cache_dir (never read: echo servers)
LOCAL = "/tmp/el_test_model_cache"  # where staging puts the weights

pytestmark = pytest.mark.core


def _pipe(name):
    transport = transport_registry.get("zmq")["transport"]()
    secret = f"{name}_secret"
    server, client = transport.create_child_pipe(f"{name}_parent", secret, name, secret)
    return server, client, f"{name}:{secret}"


async def _start_router_pool(
    name,
    ckpt_dir,
    autoscale=None,
    pool_class=OnlineVLLMPool,
    actor_kwargs=None,
    stage_weights=False,  # router tests: no weights to copy
    **pool_kwargs,
):
    server, client, pool_id = _pipe(name)
    pool = pool_class(
        name=name,
        conn=client,
        actor_class=EchoHTTPActor,
        actor_kwargs=actor_kwargs or {"model": "org/m", "cache_dir": SHARED},
        stage_weights=stage_weights,
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir=ckpt_dir,
        autoscale=autoscale,
        router_host="127.0.0.1",
        **pool_kwargs,
    )
    cluster_client = ClusterClient(node_id="test", checkpoint_dir=ckpt_dir)
    cluster_client.start()
    cluster_client.submit(pool.create_task(task_id=f"{name}-task", nnodes=1, ppn=1))
    handle = pool_class.create_handle(server, default_actor_id=pool_id, actor_class=EchoHTTPActor)
    await handle.open()
    await asyncio.wait_for(handle.wait_actor_ready(), timeout=60.0)
    address = await asyncio.wait_for(handle.get_address(), timeout=10.0)
    return handle, cluster_client, f"http://{address}"


async def _stop(handle, cluster_client, process):
    try:
        await asyncio.wait_for(handle.stop(), timeout=60.0)
    finally:
        await handle.close()
        cluster_client.teardown()
        process.terminate()
        process.join(timeout=10.0)


def _session(timeout):
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout))


def _ckpt():
    return os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")


# ---------------------------------------------------------------------------
# No cluster
# ---------------------------------------------------------------------------


def test_construction():
    assert "get_address" in OnlineVLLMPool.__actions__
    _, client, _ = _pipe("rp_construct")
    with pytest.raises(TypeError):
        OnlineVLLMPool(
            name="rp_construct",
            conn=client,
            actor_class=WorkActor,  # no get_address
            actor_kwargs={},
            task_kwargs={"nnodes": 1, "ppn": 1},
            checkpoint_dir="/tmp/x",
        )
    with pytest.raises(AssertionError, match="cache_dir"):
        OnlineVLLMPool(
            name="rp_construct",
            conn=client,
            actor_kwargs={"model": "m"},
            task_kwargs={"nnodes": 1, "ppn": 1},
            checkpoint_dir="/tmp/x",
        )
    actor_kwargs = {
        "model": "m",
        "cache_dir": SHARED,
        "autostart": True,
        "server_args": {"port": 9000, "tensor_parallel_size": 2},
    }
    with pytest.warns(UserWarning, match="port 9000 is ignored"):
        pool = OnlineVLLMPool(
            name="rp_construct",
            conn=client,
            actor_kwargs=actor_kwargs,
            task_kwargs={"nnodes": 1, "ppn": 1},
            checkpoint_dir="/tmp/x",
        )
    assert pool._actor_kwargs["server_args"] == {"tensor_parallel_size": 2}
    assert actor_kwargs["server_args"]["port"] == 9000  # the caller's dict is untouched
    assert pool._actor_kwargs["autostart"] is False  # the pool starts the servers
    with pytest.raises(ValueError, match="sync tool"):
        OnlineVLLMPool(
            name="rp_construct",
            conn=client,
            actor_kwargs=actor_kwargs,
            task_kwargs={"nnodes": 1, "ppn": 1},
            checkpoint_dir="/tmp/x",
            sync_tool="scp",
        )


# ---------------------------------------------------------------------------
# Cluster
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forwards_streams_and_addresses():
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    handle, cc, url = await _start_router_pool(
        "rp_forward", ckpt_dir, autoscale=AutoscaleConfig(min_actors=2, max_actors=2)
    )
    try:
        async with _session(30.0) as http:
            # Any method, path, query, header and body arrive unchanged.
            async with http.get(f"{url}/v1/models") as r:
                assert r.status == 201
                echo = await r.json(content_type=None)
                assert echo["method"] == "GET" and echo["path"] == "/v1/models"
                assert r.headers["x-echo-actor"] == echo["actor"]

            payload = {"model": "m", "prompt": "hi", "max_tokens": 4}
            async with http.post(f"{url}/v1/completions", json=payload) as r:
                echo = await r.json(content_type=None)
            assert echo["method"] == "POST" and json.loads(echo["body"]) == payload
            assert echo["headers"]["content-type"] == "application/json"

            odd = URL(f"{url}/odd/a%2Fb/path?x=1&y=two", encoded=True)
            async with http.put(odd, data=b"raw", headers={"X-Custom": "yes"}) as r:
                echo = await r.json(content_type=None)
            assert echo["method"] == "PUT"
            assert echo["raw_path"] == "/odd/a%2Fb/path"
            assert echo["query"] == "x=1&y=two"
            assert echo["headers"]["x-custom"] == "yes"
            assert echo["body"] == "raw"

            # Streaming: the first chunk arrives long before the last is sent.
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            times, chunks = [], []
            async with http.get(f"{url}/stream?n=5&delay=0.4") as r:
                async for line in r.content:
                    times.append(loop.time() - t0)
                    chunks.append(line.decode().strip())
            assert chunks == ["0", "1", "2", "3", "4"]
            assert times[0] < 1.0 < times[-1], times

        # The pool's get_address is the router; call_all reaches every server.
        await _wait_all_ready(handle, 2)
        addresses = await asyncio.wait_for(handle.call_all("get_address"), timeout=10.0)
        assert len(addresses) == 2 and len(set(addresses.values())) == 2
        assert url.removeprefix("http://") not in addresses.values()
        assert await asyncio.wait_for(handle.ping(), timeout=10.0) == "pong"
    finally:
        await _stop(handle, cc, process)


@pytest.mark.asyncio
async def test_requests_drive_autoscaling():
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    autoscale = AutoscaleConfig(
        min_actors=1, max_actors=3, max_inflight_per_actor=1, idle_timeout=1.0
    )
    handle, cc, url = await _start_router_pool("rp_scale", ckpt_dir, autoscale=autoscale)
    try:
        await _wait_all_ready(handle, 1)
        assert await _ready_count(handle) == 1
        async with _session(60.0) as http:

            async def slow():
                async with http.get(f"{url}/slow?t=3") as r:
                    return r.status, (await r.json(content_type=None))["actor"]

            results = await asyncio.gather(*(slow() for _ in range(3)))
        assert all(status == 201 for status, _ in results)
        assert len({actor for _, actor in results}) > 1
        assert await _ready_count(handle) == 3
        await _wait_for_size(handle, 1, timeout=15.0)
    finally:
        await _stop(handle, cc, process)


@pytest.mark.asyncio
async def test_upstream_down_is_502_and_stop_closes_router():
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    handle, cc, url = await _start_router_pool(
        "rp_down", ckpt_dir, autoscale=AutoscaleConfig(min_actors=2, max_actors=2)
    )
    stopped = False
    try:
        await _wait_all_ready(handle, 2)
        await asyncio.wait_for(handle.drop_http(), timeout=10.0)  # one child's server only
        statuses = []
        async with _session(30.0) as http:
            for _ in range(8):
                async with http.get(f"{url}/v1/models") as r:
                    statuses.append(r.status)
                    if r.status == 502:
                        assert "upstream rp_down-child-" in await r.text()
        assert 502 in statuses and 201 in statuses, statuses

        await asyncio.wait_for(handle.stop(), timeout=60.0)
        stopped = True
        async with _session(5.0) as http:
            with pytest.raises(aiohttp.ClientConnectorError):
                async with http.get(f"{url}/v1/models"):
                    pass
    finally:
        if not stopped:
            await asyncio.wait_for(handle.stop(), timeout=60.0)
        await handle.close()
        cc.teardown()
        process.terminate()
        process.join(timeout=10.0)


# ---------------------------------------------------------------------------
# Weight staging (StagingPoolForTest: copies recorded, not run)
# ---------------------------------------------------------------------------


async def _start_staging_pool(name, ckpt_dir, n, fake_node_size=None, **pool_kwargs):
    actor_kwargs = {"model": "org/m", "cache_dir": SHARED}
    if fake_node_size is not None:
        actor_kwargs["fake_node_size"] = fake_node_size
    return await _start_router_pool(
        name,
        ckpt_dir,
        autoscale=AutoscaleConfig(min_actors=n, max_actors=n),
        pool_class=StagingPoolForTest,
        actor_kwargs=actor_kwargs,
        node_local_cache=LOCAL,
        **{"stage_weights": True, **pool_kwargs},
    )


async def _cache_dirs_served(url, n):
    """The cache_dir each server that answers was started with, by actor."""
    seen = {}
    async with _session(30.0) as http:
        for _ in range(8 * n):
            async with http.get(f"{url}/v1/models") as r:
                echo = await r.json(content_type=None)
            seen[echo["actor"]] = echo["cache_dir"]
    return seen


async def _wait_all_ready(handle, n, timeout=60.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while await _ready_count(handle) < n:
        assert asyncio.get_running_loop().time() < deadline, "children never got ready"
        await asyncio.sleep(0.2)


@pytest.mark.asyncio
async def test_staging_copies_once_per_node_then_starts_from_it():
    """Four children on two pretend nodes: the pool copies to its own node once, each node
    gets one copy (children arriving together share it), and every server starts from the
    node-local copy."""
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    handle, cc, url = await _start_staging_pool("rp_stage", ckpt_dir, 4, fake_node_size=2)
    try:
        await _wait_all_ready(handle, 4)
        log = await asyncio.wait_for(handle.staging_log(), timeout=10.0)
        assert log[0] == ("pool_copy",) and log.count(("pool_copy",)) == 1
        served = await _cache_dirs_served(url, 4)
        assert len(served) == 4 and set(served.values()) == {LOCAL}, served
        nodes = {f"node-{int(name.rsplit('-', 1)[-1]) // 2}" for name in served}
        copied = [h for entry in log[1:] for h in entry[1]]
        assert sorted(copied) == sorted(nodes), f"each node copied to exactly once: {log}"
        assert len(log) - 1 <= len(nodes)  # batched: never more jobs than nodes
    finally:
        await _stop(handle, cc, process)


@pytest.mark.asyncio
async def test_staging_on_the_pools_own_node_needs_no_scatter():
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    handle, cc, url = await _start_staging_pool("rp_stage_local", ckpt_dir, 2)
    try:
        await _wait_all_ready(handle, 2)
        assert await asyncio.wait_for(handle.staging_log(), timeout=10.0) == [("pool_copy",)]
        assert set((await _cache_dirs_served(url, 2)).values()) == {LOCAL}
    finally:
        await _stop(handle, cc, process)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fail_scatter", "fail_pool_copy"])
async def test_failed_copy_falls_back_to_the_shared_cache(failure):
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    handle, cc, url = await _start_staging_pool(
        f"rp_{failure}", ckpt_dir, 2, fake_node_size=1, **{failure: True}
    )
    try:
        await _wait_all_ready(handle, 2)
        served = await _cache_dirs_served(url, 2)
        assert len(served) == 2 and set(served.values()) == {SHARED}, served
        log = await asyncio.wait_for(handle.staging_log(), timeout=10.0)
        if failure == "fail_pool_copy":
            assert log == [("pool_copy",)]  # nothing to copy from: no scatter tried
    finally:
        await _stop(handle, cc, process)


@pytest.mark.asyncio
async def test_stage_weights_off_still_starts_servers():
    ckpt_dir = _ckpt()
    process = _start_cluster(ckpt_dir)
    handle, cc, url = await _start_staging_pool(
        "rp_nostage", ckpt_dir, 2, fake_node_size=1, stage_weights=False
    )
    try:
        await _wait_all_ready(handle, 2)
        assert await asyncio.wait_for(handle.staging_log(), timeout=10.0) == []
        assert set((await _cache_dirs_served(url, 2)).values()) == {SHARED}
    finally:
        await _stop(handle, cc, process)
