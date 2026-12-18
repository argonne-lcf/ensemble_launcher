import asyncio
import multiprocessing as mp
import os
import signal
import uuid

import cloudpickle
import pytest
from actor_fixtures import WorkActor, run_pickled

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.ensemble.actor import (
    Actor,
    ActorCallError,
    ActorHandle,
    ActorLost,
    action,
    actor,
)

pytestmark = pytest.mark.core


def square(x):
    return x * x


class AddActor(Actor):
    @action
    def add(self, a, b):
        return a + b


class LifecycleActor(Actor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started = False
        self.stopped = False

    async def on_start(self):
        self.started = True

    async def on_stop(self):
        self.stopped = True

    @action
    def sum(self, *args):
        return sum(args)


# ---------------------------------------------------------------------------
# Wiring: who binds is up to the caller
# ---------------------------------------------------------------------------


def _transport():
    return transport_registry.get("zmq")["transport"]()


def _fan_out(name):
    """The handle binds, the actor dials: ``(handle conn, actor conn, actor id)``."""
    server, client = _transport().create_child_pipe(f"{name}-parent", "secret", name, "secret")
    return server, client, f"{name}:secret"


def _fan_in(name, nhandles=1):
    """The actor binds, handles dial: ``(actor conn, [handle conns])``."""
    transport = _transport()
    secret = uuid.uuid4().hex[:8]
    server = transport.get_server_connection(name, secret, address=None)
    clients = [
        transport.get_client_connection(
            f"{name}-handle-{i}",
            secret,
            remote_address=server.address,
            remote_identity=name,
            remote_secret_id=secret,
        )
        for i in range(nhandles)
    ]
    return server, clients


async def _start_in_process(a):
    """Run an actor on this loop (as `_run` does, minus waiting for it to stop)."""
    a._init_runtime()
    await a.on_start()
    await a._start_loops()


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


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_actor_decorator():
    cls = actor(square)
    assert issubclass(cls, Actor)
    _, client, _ = _fan_out("deco")
    a = cls(conn=client)
    assert a.name == "square"
    assert "call" in cls.__actions__


def test_actor_subclass():
    _, client, _ = _fan_out("adder")
    a = AddActor("adder", client)
    assert isinstance(a, Actor)
    assert a.name == "adder"
    assert a.add(3, 4) == 7


def test_actor_create_task():
    _, client, _ = _fan_out("adder-task")
    a = AddActor("adder", client)
    task = a.create_task(task_id="t0", nnodes=1, ppn=1)
    assert task.task_id == "t0"
    assert task.nnodes == 1
    assert task.ppn == 1
    assert task.executable is a


def test_actor_create_task_with_kwargs():
    _, client, _ = _fan_out("adder-task-kw")
    a = AddActor("adder", client)
    task = a.create_task(task_id="t1", nnodes=2, ppn=4, ngpus_per_process=1, tag="gpu-actor")
    assert task.ngpus_per_process == 1
    assert task.tag == "gpu-actor"
    assert task.nnodes == 2
    assert task.ppn == 4


def test_create_handle_has_the_actions():
    server, _, _ = _fan_out("sigs")
    handle = AddActor.create_handle(server)
    assert isinstance(handle, ActorHandle)
    assert "add" in AddActor._build_action_signatures()
    assert "actor_id" in str(handle.add.__signature__)


@pytest.mark.asyncio
async def test_server_handle_needs_an_actor_id():
    server, _, _ = _fan_out("no-id")
    handle = AddActor.create_handle(server)
    await handle.open()
    try:
        with pytest.raises(ValueError):
            await handle.add(1, 2)
    finally:
        await handle.close()


# ---------------------------------------------------------------------------
# Fan-in: the actor binds, handles dial it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fan_in_calls():
    actor_conn, (handle_conn,) = _fan_in("in-calls")
    a = AddActor("in-calls", actor_conn)
    handle = AddActor.create_handle(handle_conn)
    await _start_in_process(a)
    await handle.open()

    for x, y, expected in [(1, 2, 3), (10, 20, 30), (-1, 1, 0)]:
        assert await asyncio.wait_for(handle.add(x, y), timeout=5.0) == expected

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    assert handle.is_lost() and await handle.lost() == "stopped"
    await handle.close()


@pytest.mark.asyncio
async def test_fan_in_concurrent_calls():
    actor_conn, (handle_conn,) = _fan_in("in-conc")
    a = actor(square)(conn=actor_conn)
    handle = type(a).create_handle(handle_conn)
    await _start_in_process(a)
    await handle.open()

    # Calls in flight together leave in one message; each gets its own reply.
    results = await asyncio.wait_for(
        asyncio.gather(handle.call(2), handle.call(3), handle.call(5)), timeout=10.0
    )
    assert results == [4, 9, 25]

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_actor_lifecycle_hooks():
    actor_conn, (handle_conn,) = _fan_in("lifecycle")
    a = LifecycleActor("lifecycle", actor_conn)
    handle = LifecycleActor.create_handle(handle_conn)
    assert not a.started
    await _start_in_process(a)
    assert a.started
    await handle.open()

    assert await asyncio.wait_for(handle.sum(1, 2, 3), timeout=5.0) == 6

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    assert a.stopped
    await handle.close()


@pytest.mark.asyncio
async def test_fan_in_two_handles():
    actor_conn, (c1, c2) = _fan_in("in-two", nhandles=2)
    a = WorkActor("in-two", actor_conn)
    h1 = WorkActor.create_handle(c1, heartbeat_interval=0.2, heartbeat_timeout=1.0)
    h2 = WorkActor.create_handle(c2, heartbeat_interval=0.2, heartbeat_timeout=1.0)
    await _start_in_process(a)
    await h1.open()
    await h2.open()
    try:
        r1, r2 = await asyncio.wait_for(asyncio.gather(h1.add(1, 1), h2.add(2, 2)), timeout=10.0)
        assert (r1, r2) == (2, 4)
        assert a._endpoint.ready_peers == {
            c1.identity + ":" + c1.secret_id,
            c2.identity + ":" + c2.secret_id,
        }

        await asyncio.wait_for(h1.stop(), timeout=10.0)
        # The other handle hears nothing more: lost after its heartbeat timeout.
        assert "no heartbeat" in await asyncio.wait_for(h2.lost(), timeout=5.0)
        with pytest.raises(ActorLost):
            await h2.add(1, 1)
    finally:
        await h1.close()
        await h2.close()


@pytest.mark.asyncio
async def test_fan_in_handle_opens_before_the_actor():
    actor_conn, (handle_conn,) = _fan_in("in-late")
    handle = AddActor.create_handle(handle_conn, heartbeat_interval=0.2)
    await handle.open()
    try:
        waiter = asyncio.create_task(handle.wait_actor_ready())
        await asyncio.sleep(0.5)
        assert not waiter.done()
        a = AddActor("in-late", actor_conn)
        await _start_in_process(a)
        await asyncio.wait_for(waiter, timeout=5.0)  # a later hello reached it
        assert await asyncio.wait_for(handle.add(2, 3), timeout=5.0) == 5
        await asyncio.wait_for(handle.stop(), timeout=10.0)
    finally:
        await handle.close()


@pytest.mark.asyncio
async def test_fan_in_actor_drops_a_dead_handle():
    actor_conn, (handle_conn,) = _fan_in("in-dead-handle")
    a = WorkActor("in-dead-handle", actor_conn, heartbeat_interval=0.2, heartbeat_timeout=1.0)
    handle = WorkActor.create_handle(handle_conn, heartbeat_interval=0.2)
    await _start_in_process(a)
    await handle.open()
    peer = f"{handle_conn.identity}:{handle_conn.secret_id}"
    try:
        assert await asyncio.wait_for(handle.add(1, 1), timeout=5.0) == 2
        assert a._endpoint.alive(peer)
        await handle.close()  # gone without a word
        assert "no heartbeat" in await asyncio.wait_for(a._endpoint.lost(peer), timeout=5.0)
        assert peer not in a._endpoint.ready_peers
    finally:
        await a._finalize_stop(None, reply=False)


@pytest.mark.asyncio
async def test_fan_in_actor_exits_when_orphaned():
    actor_conn, (handle_conn,) = _fan_in("in-orphan")
    a = WorkActor("in-orphan", actor_conn, orphan_timeout=1.0)
    p = _spawn(a)
    handle = WorkActor.create_handle(handle_conn, heartbeat_interval=0.2)
    await handle.open()
    try:
        await asyncio.wait_for(handle.wait_actor_ready(), timeout=30.0)
        await asyncio.sleep(2.0)  # pinged: stays up past its orphan timeout
        assert p.is_alive()
        await handle.close()
        assert await _wait_exit(p, timeout=10.0)
    finally:
        p.kill()
        p.join(timeout=5)


@pytest.mark.asyncio
async def test_fan_in_actor_never_up_is_lost():
    _, (handle_conn,) = _fan_in("in-ghost")
    handle = WorkActor.create_handle(handle_conn, ready_timeout=0.3)
    await handle.open()
    try:
        with pytest.raises(ActorLost):
            await asyncio.wait_for(handle.wait_actor_ready(), timeout=5.0)
        assert "not ready after 0.3s" in await asyncio.wait_for(handle.lost(), timeout=1.0)
        with pytest.raises(ActorLost):
            await handle.add(1, 2)
    finally:
        await handle.close()


@pytest.mark.asyncio
async def test_fan_in_heartbeat_and_lost():
    actor_conn, (handle_conn,) = _fan_in("in-kill")
    a = WorkActor("in-kill", actor_conn)
    p = _spawn(a)
    handle = WorkActor.create_handle(handle_conn, heartbeat_interval=0.2, heartbeat_timeout=1.0)
    await handle.open()
    try:
        assert await asyncio.wait_for(handle.add(2, 2), timeout=30.0) == 4
        await asyncio.sleep(2.0)  # idle longer than the timeout: pings keep it alive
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
        await handle.close()


@pytest.mark.asyncio
async def test_fan_in_actor_outlives_its_handles():
    actor_conn, (c1, c2) = _fan_in("in-outlive", nhandles=2)
    a = WorkActor("in-outlive", actor_conn)
    p = _spawn(a)
    try:
        h1 = WorkActor.create_handle(c1, heartbeat_interval=0.2)
        await h1.open()
        assert await asyncio.wait_for(h1.add(1, 1), timeout=30.0) == 2
        await h1.close()
        await asyncio.sleep(1.0)
        assert p.is_alive()

        h2 = WorkActor.create_handle(c2, heartbeat_interval=0.2)
        await h2.open()
        assert await asyncio.wait_for(h2.add(2, 2), timeout=10.0) == 4
        await asyncio.wait_for(h2.stop(), timeout=10.0)
        await h2.close()
        assert await _wait_exit(p, timeout=10.0)
    finally:
        p.kill()
        p.join(timeout=5)


# ---------------------------------------------------------------------------
# Fan-out: the handle binds, actors dial it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fan_out_call_by_id():
    server, client, tid = _fan_out("out-id")
    a = AddActor("out-id", client)
    handle = AddActor.create_handle(server)
    await handle.open()
    await _start_in_process(a)

    assert await asyncio.wait_for(handle.add(10, 20, actor_id=tid), timeout=5.0) == 30
    assert await asyncio.wait_for(handle.call_action("add", (1, 2), actor_id=tid), 5.0) == 3

    await asyncio.wait_for(handle.stop(actor_id=tid), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_fan_out_default_actor_id():
    server, client, tid = _fan_out("out-default")
    a = AddActor("out-default", client)
    handle = AddActor.create_handle(server, default_actor_id=tid)
    await handle.open()
    await _start_in_process(a)

    assert await asyncio.wait_for(handle.add(5, 7), timeout=5.0) == 12

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_fan_out_two_actors():
    transport = _transport()
    server, c1 = transport.create_child_pipe("out-two-parent", "s", "out-two-a", "s")
    _, c2 = transport.create_child_pipe("out-two-parent", "s", "out-two-b", "s")
    a1, a2 = AddActor("out-two-a", c1), AddActor("out-two-b", c2)
    handle = AddActor.create_handle(server)
    await handle.open()
    await _start_in_process(a1)
    await _start_in_process(a2)

    await asyncio.wait_for(handle.wait_for_ready(expected=2), timeout=5.0)
    assert handle.ready_actors == {"out-two-a:s", "out-two-b:s"}
    results = await asyncio.wait_for(
        asyncio.gather(
            *(handle.add(i, i, actor_id=t) for i, t in enumerate(["out-two-a:s", "out-two-b:s"]))
        ),
        timeout=5.0,
    )
    assert results == [0, 2]

    await asyncio.wait_for(handle.stop(actor_id="out-two-a:s"), timeout=10.0)
    await asyncio.wait_for(handle.stop(actor_id="out-two-b:s"), timeout=10.0)
    await handle.close()


# ---------------------------------------------------------------------------
# Request ids, error replies, heartbeats (fan-out, as in a pool)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_calls_get_their_own_results():
    server, client, tid = _fan_out("priv-conc")
    a = WorkActor("priv-conc", client, max_workers=2)
    handle = WorkActor.create_handle(server, default_actor_id=tid)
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
async def test_error_reply():
    server, client, tid = _fan_out("priv-err")
    a = WorkActor("priv-err", client)
    handle = WorkActor.create_handle(server, default_actor_id=tid)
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
async def test_busy_actor_is_not_lost():
    server, client, tid = _fan_out("priv-busy")
    a = WorkActor("priv-busy", client)
    handle = WorkActor.create_handle(
        server, default_actor_id=tid, heartbeat_interval=0.1, heartbeat_timeout=0.5
    )
    await handle.open()
    await _start_in_process(a)

    # Runs 4x the heartbeat timeout in the executor: the actor's loop still pings.
    assert await asyncio.wait_for(handle.echo_after(7, 2.0), timeout=10.0) == 7
    assert handle.alive()

    await asyncio.wait_for(handle.stop(), timeout=10.0)
    await handle.close()


@pytest.mark.asyncio
async def test_fan_out_lost_when_killed():
    server, client, tid = _fan_out("priv-kill")
    a = WorkActor("priv-kill", client, heartbeat_interval=0.2)
    handle = WorkActor.create_handle(
        server, default_actor_id=tid, heartbeat_interval=0.2, heartbeat_timeout=1.0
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
async def test_fan_out_actor_exits_when_orphaned():
    server, client, tid = _fan_out("priv-orphan")
    a = WorkActor("priv-orphan", client, orphan_timeout=1.0)
    handle = WorkActor.create_handle(server, default_actor_id=tid, heartbeat_interval=0.2)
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
async def test_fan_out_actor_not_ready_in_time_is_lost():
    server, _, _ = _fan_out("priv-ghost")
    handle = WorkActor.create_handle(server, ready_timeout=0.3)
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
