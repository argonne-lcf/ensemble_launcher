"""Unit tests for orchestrator.sender.Sender: a fake send, no comm, no node."""

import asyncio

import pytest

from ensemble_launcher.comm.messages import Done
from ensemble_launcher.orchestrator.sender import Outgoing, Sender

pytestmark = pytest.mark.core


class FakeSend:
    """Records every call. Each call waits for an outcome: ``True`` / ``False`` / an
    exception, given with `answer`, or the default (set ``auto``) at once."""

    def __init__(self, auto=None):
        self.calls = []  # messages, in send order
        self.auto = auto
        self._pending = []  # futures for calls waiting on an answer

    async def __call__(self, msg):
        self.calls.append(msg)
        if self.auto is not None:
            return self.auto
        fut = asyncio.get_running_loop().create_future()
        self._pending.append(fut)
        outcome = await fut
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def answer(self, outcome, i=0):
        self._pending.pop(i).set_result(outcome)

    @property
    def waiting(self):
        return len(self._pending)


def build_one(items):
    """One message per take: its sender names the items it holds."""
    return Outgoing(Done(sender="+".join(items)), list(items))


async def settle(n=10):
    for _ in range(n):
        await asyncio.sleep(0)


async def close(*senders):
    for s in senders:
        await s.close()


# ---------------------------------------------------------------- sending


@pytest.mark.asyncio
async def test_delivered_calls_on_delivered_and_frees_slot():
    send, delivered = FakeSend(), []
    s = Sender("p", send, build_one, on_delivered=delivered.append)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    assert s.inflight == 1 and not s.all_sent()
    send.answer(True)
    await settle()
    assert len(delivered) == 1
    out = delivered[0]
    assert isinstance(out, Outgoing) and out.msg is send.calls[0] and out.data == ["a"]
    assert s.inflight == 0 and s.all_sent() and s.unacked() == []
    await asyncio.wait_for(s.outbox.join(), 1)
    await close(s)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [False, RuntimeError("boom")])
async def test_failed_send_resent_as_same_object_after_delay(first):
    send, delivered = FakeSend(), []
    s = Sender("p", send, build_one, retry_delay=0.05, on_delivered=delivered.append)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    send.answer(first)
    await settle()
    assert len(send.calls) == 1  # not resent at once
    assert len(s.unacked()) == 1
    await asyncio.sleep(0.1)
    assert len(send.calls) == 2 and send.calls[1] is send.calls[0]
    send.answer(True)
    await settle()
    assert len(delivered) == 1 and s.all_sent()
    await close(s)


@pytest.mark.asyncio
async def test_on_failed_false_drops_message():
    send, failed = FakeSend(), []

    def on_failed(out, exc):
        failed.append((out, exc))
        return False

    s = Sender("p", send, build_one, retry_delay=0.01, on_failed=on_failed)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    send.answer(False)
    await settle()
    assert len(failed) == 1 and failed[0][1] is None
    assert s.unacked() == [] and s.all_sent() and s.inflight == 0
    await asyncio.wait_for(s.outbox.join(), 1)  # items marked done
    await asyncio.sleep(0.05)
    assert len(send.calls) == 1  # never resent
    # The slot was freed: the next item goes out.
    s.outbox.put_nowait("b")
    await settle()
    assert len(send.calls) == 2
    await close(s)


@pytest.mark.asyncio
async def test_on_failed_gets_the_exception():
    send, seen = FakeSend(), []
    s = Sender("p", send, build_one, on_failed=lambda out, exc: seen.append(exc) or False)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    err = RuntimeError("x")
    send.answer(err)
    await settle()
    assert seen == [err]
    await close(s)


# ---------------------------------------------------------------- window and order


@pytest.mark.asyncio
async def test_window_one_takes_next_item_only_after_delivery():
    send = FakeSend()
    s = Sender("p", send, build_one)
    s.start()
    s.outbox.put_nowait("a")
    s.outbox.put_nowait("b")
    await settle()
    assert [m.sender for m in send.calls] == ["a"]
    assert s.outbox.qsize() == 1  # "b" not taken: no slot
    send.answer(True)
    await settle()
    assert [m.sender for m in send.calls] == ["a", "b"]
    send.answer(True)
    await settle()
    assert s.all_sent()
    await close(s)


@pytest.mark.asyncio
async def test_window_n_keeps_n_in_flight_in_queue_order():
    send = FakeSend()
    s = Sender("p", send, build_one, window=3)
    s.start()
    for x in "abcde":
        s.outbox.put_nowait(x)
    await settle()
    assert s.inflight == 3
    assert [m.sender for m in send.calls] == ["a", "b", "c"]
    send.answer(True)
    await settle()
    assert s.inflight == 3 and [m.sender for m in send.calls][-1] == "d"
    await close(s)


@pytest.mark.asyncio
async def test_resend_is_never_overtaken():
    send = FakeSend()
    s = Sender("p", send, build_one, retry_delay=0.05)
    s.start()
    s.outbox.put_nowait("a")
    s.outbox.put_nowait("b")
    await settle()
    send.answer(False)
    await asyncio.sleep(0.02)  # waiting for the resend: "b" must not go out
    assert [m.sender for m in send.calls] == ["a"]
    await asyncio.sleep(0.06)
    assert [m.sender for m in send.calls] == ["a", "a"]
    send.answer(True)
    await settle()
    assert [m.sender for m in send.calls] == ["a", "a", "b"]
    await close(s)


# ---------------------------------------------------------------- options


@pytest.mark.asyncio
async def test_merge_off_sends_one_message_per_item():
    send = FakeSend(auto=True)
    s = Sender("p", send, build_one)
    for x in "abc":
        s.outbox.put_nowait(x)
    s.start()
    await settle()
    assert [m.sender for m in send.calls] == ["a", "b", "c"]
    await close(s)


@pytest.mark.asyncio
async def test_merge_folds_items_queued_during_a_send():
    send = FakeSend()
    s = Sender("p", send, build_one, merge=True)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    for x in "bcd":
        s.outbox.put_nowait(x)
    await settle()
    assert [m.sender for m in send.calls] == ["a"]
    send.answer(True)
    await settle()
    assert [m.sender for m in send.calls] == ["a", "b+c+d"]
    send.answer(True)
    await settle()
    await asyncio.wait_for(s.outbox.join(), 1)  # all four items done
    await close(s)


@pytest.mark.asyncio
async def test_ready_holds_the_loop():
    send, ready = FakeSend(auto=True), asyncio.Event()
    s = Sender("p", send, build_one, ready=ready)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    assert send.calls == [] and s.outbox.qsize() == 1
    ready.set()
    await settle()
    assert [m.sender for m in send.calls] == ["a"]
    await close(s)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        lambda items: None,
        lambda items: 1 / 0,
        lambda items: Done(sender="x"),  # a bare message
        lambda items: (Done(sender="x"), None),  # a plain tuple
        lambda items: Outgoing("not a message"),
    ],
)
async def test_build_none_or_bad_keeps_the_loop_going(bad):
    send = FakeSend(auto=True)

    def build(items):
        return bad(items) if items[0] == "bad" else build_one(items)

    s = Sender("p", send, build)
    s.start()
    s.outbox.put_nowait("bad")
    s.outbox.put_nowait("good")
    await settle()
    assert [m.sender for m in send.calls] == ["good"]
    assert s.all_sent()
    await asyncio.wait_for(s.outbox.join(), 1)
    await close(s)


@pytest.mark.asyncio
async def test_linger_waits_then_sends_everything_queued():
    send = FakeSend(auto=True)
    s = Sender("p", send, build_one, merge=True, linger=0.2)
    s.start()
    loop = asyncio.get_running_loop()
    start = loop.time()
    s.outbox.put_nowait("a")
    await asyncio.sleep(0.1)
    s.outbox.put_nowait("b")
    await _wait(lambda: send.calls)
    assert 0.18 <= loop.time() - start < 0.4
    assert [m.sender for m in send.calls] == ["a+b"]
    await close(s)


@pytest.mark.asyncio
async def test_flush_does_not_linger():
    send = FakeSend(auto=True)
    s = Sender("p", send, build_one, merge=True, linger=60)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    s.outbox.put_nowait("b")
    assert await s.flush(1)
    assert [m.sender for m in send.calls] == ["a+b"]
    # After the flush, lingering is back.
    s.outbox.put_nowait("c")
    await asyncio.sleep(0.05)
    assert len(send.calls) == 1
    await close(s)


async def _wait(cond, timeout=2.0):
    async def poll():
        while not cond():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


# ---------------------------------------------------------------- flush, unsent, close


@pytest.mark.asyncio
async def test_flush_true_once_delivered():
    send = FakeSend(auto=True)
    s = Sender("p", send, build_one)
    s.start()
    s.outbox.put_nowait("a")
    s.outbox.put_nowait("b")
    assert await s.flush(1)
    assert s.all_sent()
    await close(s)


@pytest.mark.asyncio
async def test_flush_false_on_timeout():
    send = FakeSend(auto=False)
    s = Sender("p", send, build_one, retry_delay=0.01)
    s.start()
    s.outbox.put_nowait("a")
    assert not await s.flush(0.1)
    assert len(send.calls) > 1  # kept resending
    await close(s)


@pytest.mark.asyncio
async def test_unsent_gives_unacked_oldest_first_and_queued_items():
    send = FakeSend()
    s = Sender("p", send, build_one, window=2)
    s.start()
    for x in "abcd":
        s.outbox.put_nowait(x)
    await settle()
    outs, items = s.unsent()
    assert [o.msg.sender for o in outs] == ["a", "b"]
    assert items == ["c", "d"] and s.outbox.empty()
    await close(s)


@pytest.mark.asyncio
async def test_close_cancels_inflight_send_and_keeps_it_unacked():
    send = FakeSend()
    s = Sender("p", send, build_one)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    await s.close()
    assert s.inflight == 0
    outs, _ = s.unsent()
    assert [o.msg.sender for o in outs] == ["a"]


@pytest.mark.asyncio
async def test_after_close_a_pending_resend_never_fires():
    send = FakeSend()
    s = Sender("p", send, build_one, retry_delay=0.05)
    s.start()
    s.outbox.put_nowait("a")
    await settle()
    send.answer(False)
    await settle()
    await s.close()
    await asyncio.sleep(0.1)
    assert len(send.calls) == 1
    assert [o.msg.sender for o in s.unacked()] == ["a"]
