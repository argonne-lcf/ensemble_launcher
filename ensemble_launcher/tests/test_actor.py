import asyncio
import multiprocessing as mp
import os
import signal

import cloudpickle
import pytest
from actor_fixtures import WorkPrivateActor, WorkPublicActor, run_pickled

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.ensemble.actor import (
    Actor,
    ActorCallError,
    ActorLost,
    PrivateActor,
    action,
    actor,
)

pytestmark = pytest.mark.core


def add(a, b):
    return a + b


def square(x):
    return x * x


class AddActor(Actor):
    @action
    def add(self, a, b):
        return a + b


class LifecycleActor(Actor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = False
        self.stopped = False

    async def on_start(self):
        self.started = True

    async def on_stop(self):
        self.stopped = True

    @action
    def sum(self, *args):
        return sum(args)


def test_actor_decorator():
    add_actor = actor(add)
    assert isinstance(add_actor, Actor)
    assert add_actor._name == "add"


def test_actor_subclass():
    a = AddActor(name="adder")
    assert isinstance(a, Actor)
    assert a._name == "adder"
    assert a.add(3, 4) == 7


def test_actor_create_task():
    a = AddActor(name="adder")
    a._start_transport()
    task = a.create_task(task_id="t0", nnodes=1, ppn=1)
    assert task.task_id == "t0"
    assert task.nnodes == 1
    assert task.ppn == 1
    assert task.executable is a


def test_actor_create_task_with_kwargs():
    a = AddActor(name="adder")
    a._start_transport()
    task = a.create_task(task_id="t1", nnodes=2, ppn=4, ngpus_per_process=1, tag="gpu-actor")
    assert task.ngpus_per_process == 1
    assert task.tag == "gpu-actor"
    assert task.nnodes == 2
    assert task.ppn == 4


def test_actor_create_handle_before_transport():
    a = AddActor(name="adder")
    assert a.create_handle(timeout=1) is None


@pytest.mark.asyncio
async def test_actor_create_handle():
    a = AddActor(name="adder-handle")
    a._start_transport()
    await a._conn.open()

    os.makedirs(a._ckpt_dir, exist_ok=True)
    fname = f"{a._ckpt_dir}/{a._name}.ckpt"
    with open(fname, "w") as f:
        f.write(a._conn.get_state().serialize())

    handle = a.create_handle(timeout=1)
    assert handle is not None

    await a._conn.close()
    os.remove(fname)


async def _write_ckpt(a):
    os.makedirs(a._ckpt_dir, exist_ok=True)
    with open(f"{a._ckpt_dir}/{a._name}.ckpt", "w") as f:
        f.write(a._conn.get_state().serialize())


async def _cleanup_ckpt(a):
    fname = f"{a._ckpt_dir}/{a._name}.ckpt"
    if os.path.exists(fname):
        os.remove(fname)


@pytest.mark.asyncio
async def test_actor_single_call():
    a = AddActor(name="actor-single")
    a._start_transport()
    await a._conn.open()
    await _write_ckpt(a)
    handle = a.create_handle(timeout=1)

    await handle.open()

    a._init_runtime()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())

    result = await asyncio.wait_for(handle.add(3, 4), timeout=5.0)
    assert result == 7

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()
    await _cleanup_ckpt(a)


@pytest.mark.asyncio
async def test_actor_concurrent_calls():
    a = actor(square)
    a._start_transport()
    await a._conn.open()
    await _write_ckpt(a)
    handle = a.create_handle(timeout=1)

    await handle.open()

    a._init_runtime()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())

    # Calls in flight together leave in one message; each gets its own reply.
    results = await asyncio.wait_for(
        asyncio.gather(handle.call(2), handle.call(3), handle.call(5)), timeout=10.0
    )
    assert results == [4, 9, 25]

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()
    await _cleanup_ckpt(a)


@pytest.mark.asyncio
async def test_actor_multiple_calls():
    a = AddActor(name="actor-multi")
    a._start_transport()
    await a._conn.open()
    await _write_ckpt(a)
    handle = a.create_handle(timeout=1)

    await handle.open()

    a._init_runtime()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())

    for x, y, expected in [(1, 2, 3), (10, 20, 30), (-1, 1, 0)]:
        result = await asyncio.wait_for(handle.add(x, y), timeout=5.0)
        assert result == expected, f"add({x}, {y}) expected {expected}, got {result}"

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()
    await _cleanup_ckpt(a)


@pytest.mark.asyncio
async def test_actor_lifecycle_hooks():
    a = LifecycleActor(name="lifecycle")
    a._start_transport()
    await a._conn.open()
    await _write_ckpt(a)
    handle = a.create_handle(timeout=1)

    await handle.open()

    a._init_runtime()

    assert not a.started
    await a.on_start()
    assert a.started

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())

    result = await asyncio.wait_for(handle.sum(1, 2, 3), timeout=5.0)
    assert result == 6

    await asyncio.wait_for(handle.stop(), timeout=10.0)

    assert a.stopped

    await handle.close()
    await _cleanup_ckpt(a)


class AddPrivateActor(PrivateActor):
    @action
    def add(self, a, b):
        return a + b


@pytest.mark.asyncio
async def test_private_actor_single_call():
    transport = transport_registry.get("zmq")["transport"]()
    server = transport.get_server_connection("parent", "secret", address=None)
    client = transport.get_client_connection(
        "priv-actor",
        "secret",
        remote_address=server.address,
        remote_identity="parent",
        remote_secret_id="secret",
    )
    server.add_expected_remote("priv-actor", "secret")

    a = AddPrivateActor(name="priv-actor", client_conn=client)
    handle = AddPrivateActor.create_handle(server)

    a._init_runtime()
    await handle.open()
    await a._conn.open()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())
    a._ready_task = asyncio.create_task(a._signal_ready())

    result = await asyncio.wait_for(
        handle.call_action("add", (10, 20), target_id="priv-actor:secret"), timeout=5.0
    )
    assert result == 30

    await asyncio.wait_for(handle.stop(actor_id="priv-actor:secret"), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_private_actor_handle_getattr():
    transport = transport_registry.get("zmq")["transport"]()
    server = transport.get_server_connection("parent-getattr", "secret", address=None)
    client = transport.get_client_connection(
        "priv-getattr",
        "secret",
        remote_address=server.address,
        remote_identity="parent-getattr",
        remote_secret_id="secret",
    )
    server.add_expected_remote("priv-getattr", "secret")

    a = AddPrivateActor(name="priv-getattr", client_conn=client)
    handle = AddPrivateActor.create_handle(server)

    a._init_runtime()
    await handle.open()
    await a._conn.open()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())
    a._ready_task = asyncio.create_task(a._signal_ready())

    result = await asyncio.wait_for(handle.add(10, 20, actor_id="priv-getattr:secret"), timeout=5.0)
    assert result == 30

    await asyncio.wait_for(handle.stop(actor_id="priv-getattr:secret"), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_private_actor_handle_default_target_id():
    transport = transport_registry.get("zmq")["transport"]()
    server = transport.get_server_connection("parent-default", "secret", address=None)
    client = transport.get_client_connection(
        "priv-default",
        "secret",
        remote_address=server.address,
        remote_identity="parent-default",
        remote_secret_id="secret",
    )
    server.add_expected_remote("priv-default", "secret")

    a = AddPrivateActor(name="priv-default", client_conn=client)
    handle = AddPrivateActor.create_handle(server, default_target_id="priv-default:secret")

    a._init_runtime()
    await handle.open()
    await a._conn.open()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())
    a._ready_task = asyncio.create_task(a._signal_ready())

    result = await asyncio.wait_for(handle.add(5, 7), timeout=5.0)
    assert result == 12

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_private_actor_concurrent_calls():
    transport = transport_registry.get("zmq")["transport"]()
    server = transport.get_server_connection("parent-batch", "secret", address=None)
    client = transport.get_client_connection(
        "priv-batch",
        "secret",
        remote_address=server.address,
        remote_identity="parent-batch",
        remote_secret_id="secret",
    )
    server.add_expected_remote("priv-batch", "secret")

    a = AddPrivateActor(name="priv-batch", client_conn=client)
    handle = AddPrivateActor.create_handle(server)

    a._init_runtime()
    await handle.open()
    await a._conn.open()

    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())
    a._ready_task = asyncio.create_task(a._signal_ready())

    tid = "priv-batch:secret"
    results = await asyncio.wait_for(
        asyncio.gather(*(handle.add(a, b, actor_id=tid) for a, b in [(1, 2), (3, 4), (5, 6)])),
        timeout=5.0,
    )
    assert results == [3, 7, 11]

    await asyncio.wait_for(handle.stop(actor_id="priv-batch:secret"), timeout=10.0)
    await handle.close()


# ---------------------------------------------------------------------------
# Request ids, error replies, heartbeats
# ---------------------------------------------------------------------------


def _private_pair(name, parent):
    transport = transport_registry.get("zmq")["transport"]()
    server, client = transport.create_child_pipe(parent, "secret", name, "secret")
    return server, client, f"{name}:secret"


async def _start_in_process(a):
    a._init_runtime()
    await a._conn.open()
    a._recv_task = asyncio.create_task(a._recv())
    a._send_task = asyncio.create_task(a._send())
    a._main_loop_task = asyncio.create_task(a._main_loop())
    a._ready_task = asyncio.create_task(a._signal_ready())


def _spawn(a) -> mp.Process:
    p = mp.Process(target=run_pickled, args=(cloudpickle.dumps(a),), daemon=True)
    p.start()
    return p


async def _wait_exit(p: mp.Process, timeout: float) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while p.is_alive() and loop.time() < deadline:
        await asyncio.sleep(0.1)
    return not p.is_alive()


@pytest.mark.asyncio
async def test_private_actor_concurrent_calls_get_their_own_results():
    server, client, tid = _private_pair("priv-conc", "parent-conc")
    a = WorkPrivateActor(name="priv-conc", client_conn=client, max_workers=2)
    handle = WorkPrivateActor.create_handle(server, default_target_id=tid)
    await handle.open()
    await _start_in_process(a)

    # The first finishes last: matched by action name alone, the results would swap.
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(handle.echo_after("first", 0.6), handle.echo_after("second", 0.1)),
        timeout=10.0,
    )
    assert (r1, r2) == ("first", "second")

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_private_actor_error_reply():
    server, client, tid = _private_pair("priv-err", "parent-err")
    a = WorkPrivateActor(name="priv-err", client_conn=client)
    handle = WorkPrivateActor.create_handle(server, default_target_id=tid)
    await handle.open()
    await _start_in_process(a)

    with pytest.raises(ActorCallError) as info:
        await asyncio.wait_for(handle.fail("boom"), timeout=10.0)
    assert not isinstance(info.value, ActorLost)
    assert info.value.info["type"] == "ValueError"
    assert "boom" in str(info.value)
    # The actor keeps serving.
    assert await asyncio.wait_for(handle.add(1, 2), timeout=10.0) == 3

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_private_actor_busy_is_not_lost():
    server, client, tid = _private_pair("priv-busy", "parent-busy")
    a = WorkPrivateActor(name="priv-busy", client_conn=client)
    handle = WorkPrivateActor.create_handle(
        server, default_target_id=tid, heartbeat_interval=0.1, heartbeat_timeout=0.5
    )
    await handle.open()
    await _start_in_process(a)

    # Runs 4x the heartbeat timeout in the executor: the actor's loop still answers pings.
    assert await asyncio.wait_for(handle.echo_after(7, 2.0), timeout=10.0) == 7
    assert handle.alive()

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_private_actor_lost_when_killed():
    server, client, tid = _private_pair("priv-kill", "parent-kill")
    a = WorkPrivateActor(name="priv-kill", client_conn=client)
    handle = WorkPrivateActor.create_handle(
        server, default_target_id=tid, heartbeat_interval=0.2, heartbeat_timeout=1.0
    )
    await handle.open()
    p = _spawn(a)
    try:
        await asyncio.wait_for(handle.wait_for_ready(expected=1), timeout=30.0)
        assert await asyncio.wait_for(handle.add(2, 3), timeout=10.0) == 5
        assert handle.alive()

        pending = asyncio.create_task(handle.slow(60))
        await asyncio.sleep(0.3)
        os.kill(p.pid, signal.SIGKILL)

        await asyncio.wait_for(handle.lost(), timeout=5.0)
        assert not handle.alive()
        with pytest.raises(ActorLost):
            await asyncio.wait_for(pending, timeout=1.0)
        with pytest.raises(ActorLost):
            await handle.add(1, 1)
    finally:
        p.kill()
        p.join(timeout=5)
        await handle.close()


@pytest.mark.asyncio
async def test_private_actor_exits_when_orphaned():
    server, client, tid = _private_pair("priv-orphan", "parent-orphan")
    a = WorkPrivateActor(name="priv-orphan", client_conn=client, orphan_timeout=1.0)
    handle = WorkPrivateActor.create_handle(server, default_target_id=tid, heartbeat_interval=0.2)
    await handle.open()
    p = _spawn(a)
    try:
        await asyncio.wait_for(handle.wait_for_ready(expected=1), timeout=30.0)
        await asyncio.sleep(2.0)  # pinged: stays up past its orphan timeout
        assert p.is_alive()
        await handle.close()
        assert await _wait_exit(p, timeout=10.0)
    finally:
        p.kill()
        p.join(timeout=5)


@pytest.mark.asyncio
async def test_private_handle_actor_not_ready_in_time_is_lost():
    server, _, _ = _private_pair("priv-ghost", "parent-ghost")
    handle = WorkPrivateActor.create_handle(server, ready_timeout=0.3)
    await handle.open()
    try:
        tid = "never-started:secret"
        with pytest.raises(ActorLost):
            await asyncio.wait_for(handle.wait_actor_ready(tid), timeout=5.0)
        reason = await asyncio.wait_for(handle.lost(tid), timeout=1.0)
        assert "not ready after 0.3s" in reason
        with pytest.raises(ActorLost):
            await handle.add(1, 2, actor_id=tid)
    finally:
        await handle.close()


def _public_actor(name, tmp_path):
    return WorkPublicActor(name=name, ckpt_dir=str(tmp_path / "ckpt"))


@pytest.mark.asyncio
async def test_public_actor_heartbeat_and_lost(tmp_path):
    a = _public_actor("pub-kill", tmp_path)
    p = _spawn(a)
    handle = None
    try:
        handle = await asyncio.to_thread(
            a.create_handle, 30, heartbeat_interval=0.2, heartbeat_timeout=1.0
        )
        await handle.open()
        assert await asyncio.wait_for(handle.add(2, 2), timeout=10.0) == 4
        await asyncio.sleep(2.0)  # idle longer than the timeout: pongs keep it alive
        assert handle.alive()

        pending = asyncio.create_task(handle.slow(60))
        await asyncio.sleep(0.3)
        os.kill(p.pid, signal.SIGKILL)
        await asyncio.wait_for(handle.lost(), timeout=5.0)
        with pytest.raises(ActorLost):
            await asyncio.wait_for(pending, timeout=1.0)
    finally:
        p.kill()
        p.join(timeout=5)
        if handle is not None:
            await handle.close()


@pytest.mark.asyncio
async def test_public_actor_outlives_its_handles(tmp_path):
    a = _public_actor("pub-outlive", tmp_path)
    p = _spawn(a)
    try:
        h1 = await asyncio.to_thread(a.create_handle, 30, heartbeat_interval=0.2)
        await h1.open()
        assert await asyncio.wait_for(h1.add(1, 1), timeout=10.0) == 2
        await h1.close()
        await asyncio.sleep(1.0)
        assert p.is_alive()

        h2 = await asyncio.to_thread(a.create_handle, 30, heartbeat_interval=0.2)
        await h2.open()
        assert await asyncio.wait_for(h2.add(2, 2), timeout=10.0) == 4
        await asyncio.wait_for(h2.stop(), timeout=10.0)
        await h2.close()
        assert await _wait_exit(p, timeout=10.0)
    finally:
        p.kill()
        p.join(timeout=5)


if __name__ == "__main__":
    from ensemble_launcher import EnsembleLauncher
    from ensemble_launcher.config import LauncherConfig, SystemConfig
    from ensemble_launcher.orchestrator import ClusterClient

    async def main():
        sys_config = SystemConfig(name="local")
        launcher_config = LauncherConfig(
            cluster=True,
            checkpoint_dir="./ckpt_dir",
            task_flush_interval=0.5,
            result_flush_interval=0.5,
        )
        el = EnsembleLauncher(
            ensemble_file={}, system_config=sys_config, launcher_config=launcher_config
        )
        el.start()
        with ClusterClient(checkpoint_dir="./ckpt_dir") as client:
            actor = AddActor(name="add_actor")
            task = actor.create_task(task_id="actor_task")
            client.submit(task)
            handle = actor.create_handle()
            await handle.open()
            result = await handle.add(1, 2)
        return result

    asyncio.run(main())
