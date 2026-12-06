"""Any stop closes a node; results and Done go up only when its parent asks (Stop). The root
has no parent: its stop signal (SIGTERM / request_stop) is the graceful one."""

import asyncio
import logging

import pytest

from ensemble_launcher.comm.messages import Stop
from ensemble_launcher.config import LauncherConfig
from ensemble_launcher.orchestrator import AsyncMaster, AsyncWorker

pytestmark = pytest.mark.core


class _StopComm:
    """A comm whose parent sends Stop only when told to, and dies only when told to."""

    def __init__(self):
        self.parent_dead_event = asyncio.Event()
        self.parent_stop = asyncio.Event()

    async def recv_message_from_parent(self, cls, block=False, timeout=None):
        await self.parent_stop.wait()
        return Stop(sender="main")


def _node(cls, with_parent: bool):
    config = LauncherConfig()
    node = cls("main.m0" if with_parent else "main", config)
    if with_parent:
        node.set_parent(AsyncMaster("main", config).info())
    node.logger = logging.getLogger("test_stop_signal")
    node._comm = _StopComm()
    return node


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [AsyncMaster, AsyncWorker])
async def test_stop_signal_on_root_is_graceful(cls):
    n = _node(cls, with_parent=False)
    n.request_stop()  # SIGTERM calls the same
    assert await asyncio.wait_for(n._wait_for_stop_condition(), 5) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [AsyncMaster, AsyncWorker])
async def test_stop_signal_on_child_closes(cls):
    n = _node(cls, with_parent=True)
    n.request_stop()
    assert await asyncio.wait_for(n._wait_for_stop_condition(), 5) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [AsyncMaster, AsyncWorker])
async def test_parent_dead_closes(cls):
    n = _node(cls, with_parent=True)
    n._comm.parent_dead_event.set()
    assert await asyncio.wait_for(n._wait_for_stop_condition(), 5) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [AsyncMaster, AsyncWorker])
async def test_parent_stop_is_graceful(cls):
    n = _node(cls, with_parent=True)
    n._comm.parent_stop.set()
    assert await asyncio.wait_for(n._wait_for_stop_condition(), 5) is True


@pytest.mark.asyncio
async def test_closing_master_sends_nothing_and_exits():
    m = _node(AsyncMaster, with_parent=True)
    calls = []

    async def stop():
        calls.append("stop")

    async def must_not_run(*a, **k):
        raise AssertionError("a closing master must not stop children or send results")

    m.stop = stop
    m._propagate_stop = must_not_run
    m._flush_results = must_not_run
    m._send_final_status_and_done = must_not_run
    m.request_stop()
    # Awaited in this task, not through wait_for: before 3.12 wait_for runs it in a task of
    # its own, and a SystemExit raised in a task escapes the event loop instead.
    with pytest.raises(SystemExit):
        await m._wait_for_finish()
    assert calls == ["stop"]
