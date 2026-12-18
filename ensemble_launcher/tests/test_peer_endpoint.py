import asyncio
import uuid

import pytest

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.ensemble.actor_errors import ActorLost
from ensemble_launcher.ensemble.peer_endpoint import _PeerEndpoint

pytestmark = pytest.mark.core


def _pair(name, **kwargs):
    """A server endpoint and a client endpoint dialing it, not open yet."""
    transport = transport_registry.get("zmq")["transport"]()
    secret = uuid.uuid4().hex[:8]
    server, client = transport.create_child_pipe(f"{name}-srv", secret, f"{name}-cli", secret)
    return (
        _PeerEndpoint(server, **kwargs),
        _PeerEndpoint(client, **kwargs),
        f"{name}-srv:{secret}",
        f"{name}-cli:{secret}",
    )


async def _close(*endpoints):
    for e in endpoints:
        await e.close()


@pytest.mark.asyncio
async def test_send_needs_a_peer():
    srv, cli, srv_id, cli_id = _pair("ep-peer")
    await srv.open()
    try:
        with pytest.raises(ValueError):
            srv.send(None, "x")
        assert srv._outbox.qsize() == 0  # nothing queued
        assert cli.default_peer == srv_id
        with pytest.raises(ValueError):
            cli.resolve_peer("someone-else:x")
    finally:
        await _close(srv)


@pytest.mark.asyncio
async def test_default_peer_on_a_server():
    transport = transport_registry.get("zmq")["transport"]()
    server, client = transport.create_child_pipe("ep-def-srv", "s", "ep-def-cli", "s")
    srv = _PeerEndpoint(server, default_peer="ep-def-cli:s")
    cli = _PeerEndpoint(client)
    await srv.open()
    await cli.open()
    try:
        await asyncio.wait_for(srv.wait_ready(), timeout=5.0)
        srv.send(None, "hello")
        peer, _, data = await asyncio.wait_for(cli.recv(), timeout=5.0)
        assert (peer, data) == ("ep-def-srv:s", "hello")
    finally:
        await _close(cli, srv)


@pytest.mark.asyncio
async def test_hello_makes_both_sides_ready():
    srv, cli, srv_id, cli_id = _pair("ep-hello", heartbeat_interval=None)
    await srv.open()
    await cli.open()
    try:
        # No heartbeats at all: the client's hello and the server's answer do it.
        await asyncio.wait_for(srv.wait_ready(cli_id), timeout=5.0)
        await asyncio.wait_for(cli.wait_ready(), timeout=5.0)
        assert srv.ready_peers == {cli_id} and cli.ready_peers == {srv_id}
    finally:
        await _close(cli, srv)


@pytest.mark.asyncio
async def test_delivery_both_ways_and_dedup():
    srv, cli, srv_id, cli_id = _pair("ep-dedup")
    await srv.open()
    await cli.open()
    try:
        cli.send(None, {"n": 1}, msg_id="m1")
        cli.send(None, {"n": 1}, msg_id="m1")  # a resend of the same message
        cli.send(None, {"n": 2})
        got = [await asyncio.wait_for(srv.recv(), timeout=5.0) for _ in range(2)]
        assert [(p, d) for p, _, d in got] == [(cli_id, {"n": 1}), (cli_id, {"n": 2})]
        await asyncio.sleep(0.2)
        assert srv._inbox.empty()

        srv.send(cli_id, "back")
        peer, _, data = await asyncio.wait_for(cli.recv(), timeout=5.0)
        assert (peer, data) == (srv_id, "back")
        await asyncio.wait_for(srv.flush(1.0), timeout=2.0)
    finally:
        await _close(cli, srv)


@pytest.mark.asyncio
async def test_loss_and_recovery():
    srv, cli, srv_id, cli_id = _pair("ep-loss", heartbeat_interval=0.1, heartbeat_timeout=0.5)
    lost_calls = []
    srv.on_peer_lost = lambda p, r: lost_calls.append((p, r))
    await srv.open()
    await cli.open()
    try:
        await asyncio.wait_for(srv.wait_ready(cli_id), timeout=5.0)
        await asyncio.sleep(1.0)  # pings both ways keep each side alive
        assert srv.alive(cli_id) and cli.alive()

        cli._tasks[2].cancel()  # the client stops pinging (and its pongs stop too:
        cli._tasks[0].cancel()  # it no longer reads)
        reason = await asyncio.wait_for(srv.lost(cli_id), timeout=5.0)
        assert "no heartbeat" in reason and lost_calls == [(cli_id, reason)]
        assert cli_id not in srv.ready_peers

        cli.send(None, "back again")  # anything heard from it makes it ready again
        peer, _, data = await asyncio.wait_for(srv.recv(), timeout=5.0)
        assert data == "back again" and srv.is_ready(cli_id) and not srv.is_lost(cli_id)
    finally:
        await _close(cli, srv)


@pytest.mark.asyncio
async def test_forget():
    srv, cli, srv_id, cli_id = _pair("ep-forget", heartbeat_interval=0.1)
    await srv.open()
    await cli.open()
    try:
        await asyncio.wait_for(srv.wait_ready(cli_id), timeout=5.0)
        srv.mark_lost(cli_id, "stopped")
        srv.forget(cli_id)
        cli.send(None, "ignored")
        await asyncio.sleep(0.3)
        assert srv._inbox.empty()
        assert cli_id not in srv.ready_peers and cli_id not in srv._tracked
        assert await srv.lost(cli_id) == "stopped"  # why it went is kept
    finally:
        await _close(cli, srv)


@pytest.mark.asyncio
async def test_ready_timeout():
    transport = transport_registry.get("zmq")["transport"]()
    server = transport.get_server_connection("ep-ghost", "s", address=None)
    srv = _PeerEndpoint(server, ready_timeout=0.2)
    await srv.open()
    try:
        with pytest.raises(ActorLost):
            await asyncio.wait_for(srv.wait_ready("nobody:s"), timeout=5.0)
        assert "not ready after 0.2s" in await srv.lost("nobody:s")
        assert "nobody:s" not in srv._tracked  # an unknown server peer is never pinged
    finally:
        await srv.close()
