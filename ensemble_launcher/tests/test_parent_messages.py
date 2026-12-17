"""A node's parent messages come through one queue (``comm.from_parent``) in no guaranteed
order: the handshake keeps what lands before the NodeUpdate, and the one consumer handles it
first."""

import asyncio
import logging
import socket
from types import SimpleNamespace

import pytest

from ensemble_launcher.comm.messages import NodeUpdate, Stop, TaskUpdate
from ensemble_launcher.config import LauncherConfig, SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.orchestrator import AsyncMaster, AsyncWorker
from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

pytestmark = pytest.mark.core


async def _yes(*a, **k):
    return True


def _node(cls):
    config = LauncherConfig()
    n = cls("main.c0", config)
    n.set_parent(AsyncMaster("main", config).info())
    n.logger = logging.getLogger("test_parent_messages")
    n._comm = SimpleNamespace(
        from_parent=asyncio.Queue(),
        parent_dead_event=asyncio.Event(),
        sync_heartbeat_with_parent=_yes,
    )
    return n


def _node_update():
    node = NodeResourceList.from_config(SystemConfig(name="local", ncpus=2))
    return NodeUpdate(nodes=JobResource(resources=[node], nodes=[socket.gethostname()]))


def _task_update():
    return TaskUpdate.from_tasks([Task(task_id="t0", nnodes=1, ppn=1, executable="echo")])


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [AsyncMaster, AsyncWorker])
async def test_messages_before_the_node_update_are_kept_and_handled_first(cls):
    n = _node(cls)
    early = _task_update()
    for msg in (early, Stop(), _node_update()):
        n._comm.from_parent.put_nowait(("data", [b"main:s", *msg.to_byte_array()]))
    await asyncio.wait_for(n._sync_with_parent(), 5)
    assert n._init_nodes is not None
    assert [type(m) for m in n._early_from_parent] == [TaskUpdate, Stop]

    routed = []
    if cls is AsyncMaster:

        async def route(msg, client_id=None):
            routed.append(msg)

        n._route_tasks = route
    else:
        n._update_tasks = lambda msg, client_id=None: routed.append(msg)
    consumer = asyncio.create_task(n._parent_message_monitor())
    await asyncio.wait_for(n._parent_stop.wait(), 5)
    assert [m.uids() for m in routed] == [early.uids()] and not n._early_from_parent
    consumer.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [AsyncMaster, AsyncWorker])
async def test_parent_dying_during_the_handshake_raises(cls):
    n = _node(cls)
    n._comm.parent_dead_event.set()
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(n._sync_with_parent(), 5)


@pytest.mark.asyncio
async def test_bin_packing_layout_with_stop_before_any_task_does_not_hang():
    m = _node(AsyncMaster)
    m._comm.from_parent.put_nowait(("data", [b"main:s", *Stop().to_byte_array()]))
    await asyncio.wait_for(m._receive_first_task_update(), 5)
    assert [type(x) for x in m._early_from_parent] == [Stop]  # left for the consumer
