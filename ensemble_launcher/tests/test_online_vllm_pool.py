"""OnlineVLLMPool's router, with EchoHTTPActor standing in for vLLM servers (no GPU)."""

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

pytestmark = pytest.mark.core


def _pipe(name):
    transport = transport_registry.get("zmq")["transport"]()
    secret = f"{name}_secret"
    server, client = transport.create_child_pipe(f"{name}_parent", secret, name, secret)
    return server, client, f"{name}:{secret}"


async def _start_router_pool(name, ckpt_dir, autoscale=None, **pool_kwargs):
    server, client, pool_id = _pipe(name)
    pool = OnlineVLLMPool(
        name=name,
        conn=client,
        actor_class=EchoHTTPActor,
        actor_kwargs={},
        task_kwargs={"nnodes": 1, "ppn": 1},
        checkpoint_dir=ckpt_dir,
        autoscale=autoscale,
        router_host="127.0.0.1",
        **pool_kwargs,
    )
    cluster_client = ClusterClient(node_id="test", checkpoint_dir=ckpt_dir)
    cluster_client.start()
    cluster_client.submit(pool.create_task(task_id=f"{name}-task", nnodes=1, ppn=1))
    handle = OnlineVLLMPool.create_handle(
        server, default_actor_id=pool_id, actor_class=EchoHTTPActor
    )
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
    actor_kwargs = {"model": "m", "server_args": {"port": 9000, "tensor_parallel_size": 2}}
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
