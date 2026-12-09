"""One reliable sender: takes items off a queue and sends them, one window per peer.

A `Sender` owns an outbox (an `asyncio.Queue`), a loop that takes items from it, and the
send/resend logic. It knows nothing about tasks, results, children or destinations: the
owner says how items become a message (`build`), how a message is sent (`send`), and what
to do when a send is delivered or fails.

The rules it keeps:

- **Window.** At most ``window`` sends are in flight. A slot is taken *before* the next
  item, so while sends are out, new work waits in the outbox (and, with ``merge``, leaves
  together in the next message).
- **Same-object resend, same slot.** A failed send is resent as the same message object
  (it keeps its ``message_id``, so a receiver that already got it drops the copy), in the
  slot the first send held, so nothing newer overtakes it.
- **Always wait before a resend** (``retry_delay``): an unreachable peer fails at once, so
  resending without a wait spins.
- **Callbacks are synchronous**, run in the send task's done-callback on the loop, so
  checking state and resending happen as one step.
- **A closed sender never sends again**: a resend still waiting on its delay does nothing.
- **Linger** (optional, with ``merge``): after taking the first item, wait ``linger``
  seconds, then send everything queued as one message. `flush` cuts the wait short.
- **``outbox.join()`` means "delivered"**: items are marked done only when their message
  was delivered, or when the owner dropped it (``on_failed`` returned False, or ``build``
  had nothing to send).
"""

import asyncio
import functools
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from ensemble_launcher.comm.messages import Message


class Outgoing(NamedTuple):
    """What ``build`` returns: the message to send, and anything the owner needs back in
    its callbacks (e.g. the store handles of a TaskUpdate's tasks). The sender only sends
    ``msg`` and never opens ``data``."""

    msg: Message
    data: Any = None


@dataclass
class _Entry:
    out: Outgoing
    nitems: int  # outbox items it holds, marked done on delivery


class Sender:
    """Send the items put on ``outbox``, reliably and in order, at most ``window`` at once.

    Args:
        name: for logs ("main.w3", "parent", "client-ab12").
        send: the comm call; returns True once the message was delivered (ACKed).
        build: turns the items taken in one go into an `Outgoing`, or None when there is
            nothing to send (e.g. every item is stale).
        outbox: the queue to send from; a new one if not given.
        merge: take one item and everything else already queued, not one item.
        linger: with ``merge``, seconds to wait after taking the first item, so more join
            the message. 0: no wait.
        ready: wait for this event before the first send.
        window: max sends in flight.
        retry_delay: seconds to wait before every resend.
        on_delivered: called with the `Outgoing` once delivered.
        on_failed: called with the `Outgoing` and the exception (None if the send returned
            False); True: resend, False: drop. Default: resend.
    """

    def __init__(
        self,
        name: str,
        send: Callable[[Message], Awaitable[bool]],
        build: Callable[[list], Optional[Outgoing]],
        *,
        outbox: Optional[asyncio.Queue] = None,
        merge: bool = False,
        linger: float = 0.0,
        ready: Optional[asyncio.Event] = None,
        window: int = 1,
        retry_delay: float = 1.0,
        on_delivered: Optional[Callable[[Outgoing], None]] = None,
        on_failed: Optional[Callable[[Outgoing, Optional[BaseException]], bool]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.name = name
        self.outbox: asyncio.Queue = outbox if outbox is not None else asyncio.Queue()
        self._send = send
        self._build = build
        self._merge = merge
        self._linger = linger
        self._wake = asyncio.Event()  # set by flush(): stop lingering
        self._flushing = 0  # flush() calls running: send without lingering
        self._ready = ready
        self._window = asyncio.Semaphore(max(1, window))
        self._retry_delay = retry_delay
        self._on_delivered = on_delivered
        self._on_failed = on_failed
        self.logger = logger or logging.getLogger(__name__)

        # Taken and not delivered yet (incl. waiting for a resend), oldest first.
        self._unacked: Dict[int, _Entry] = {}
        self._inflight: Set[asyncio.Task] = set()
        self._loop_task: Optional[asyncio.Task] = None
        self._closed = False

    # ------------------------------------------------------------------ #
    #  public                                                             #
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start the loop. A second call does nothing."""
        if self._loop_task is None and not self._closed:
            self._loop_task = asyncio.create_task(self._loop())

    @property
    def inflight(self) -> int:
        """Sends running now."""
        return len(self._inflight)

    def unacked(self) -> List[Outgoing]:
        """Taken and not delivered yet (incl. waiting for a resend), oldest first."""
        return [e.out for e in self._unacked.values()]

    def all_sent(self) -> bool:
        """Nothing queued and every message taken was delivered."""
        return self.outbox.empty() and not self._unacked

    async def flush(self, timeout: float) -> bool:
        """Wait until everything queued was delivered: True, or False after ``timeout``.
        Nothing lingers meanwhile: what is queued goes out as soon as a slot is free."""
        self._flushing += 1
        self._wake.set()
        try:
            await asyncio.wait_for(self.outbox.join(), timeout)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            self._flushing -= 1

    def unsent(self) -> Tuple[List[Outgoing], List[Any]]:
        """What was never delivered: the unacked messages (oldest first), and the items still
        queued, which are removed from the outbox (only the owner knows how to save them)."""
        items = []
        while not self.outbox.empty():
            items.append(self.outbox.get_nowait())
            self.outbox.task_done()
        return self.unacked(), items

    async def close(self) -> None:
        """Stop for good: cancel the loop and every send in flight. Unacked messages are kept
        for `unsent`; a resend still waiting on its delay does nothing when it fires."""
        self._closed = True
        tasks = [t for t in (self._loop_task, *self._inflight) if t is not None]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # ------------------------------------------------------------------ #
    #  private                                                            #
    # ------------------------------------------------------------------ #

    async def _loop(self) -> None:
        if self._ready is not None:
            await self._ready.wait()
        while True:
            await self._window.acquire()  # slot first: new work waits in the outbox
            items = [await self.outbox.get()]
            if self._merge and self._linger > 0 and not self._flushing:
                self._wake.clear()
                try:  # let more items join; a flush stops the wait
                    await asyncio.wait_for(self._wake.wait(), self._linger)
                except asyncio.TimeoutError:
                    pass
            if self._merge:
                while not self.outbox.empty():
                    items.append(self.outbox.get_nowait())
            n = len(items)
            try:
                out = self._build(items)
                if out is not None and not (
                    isinstance(out, Outgoing) and isinstance(out.msg, Message)
                ):
                    raise TypeError(
                        f"build must return an Outgoing(msg: Message, data) or None, "
                        f"got {type(out).__name__}"
                    )
            except Exception as e:
                self.logger.error(f"Sender {self.name}: build failed, dropping {n} items: {e}")
                out = None
            if out is None:
                self._finish_items(n)
                self._window.release()
                continue
            self._unacked[id(out)] = _Entry(out, n)
            self._submit(out)

    def _submit(self, out: Outgoing) -> None:
        """Start one send of ``out.msg``, in the slot the caller holds. Used for the first
        send and for every resend; a closed sender does nothing (drops a stale resend)."""
        if self._closed:
            return
        t = asyncio.create_task(self._send(out.msg))
        self._inflight.add(t)
        t.add_done_callback(functools.partial(self._on_done, out))

    def _on_done(self, out: Outgoing, task: asyncio.Task) -> None:
        """A send finished: free its slot, or resend the same message in it."""
        self._inflight.discard(task)
        if task.cancelled():
            self._window.release()  # stays unacked: the owner can still save it
            return
        exc = task.exception()
        if exc is None and task.result():
            entry = self._unacked.pop(id(out), None)
            self._finish_items(entry.nitems if entry else 0)
            if self._on_delivered is not None:
                try:
                    self._on_delivered(out)
                except Exception as e:
                    self.logger.error(f"Sender {self.name}: on_delivered failed: {e}")
            self._window.release()
            return

        if self._on_failed is None:
            self.logger.warning(
                f"Sender {self.name}: send of {type(out.msg).__name__} failed"
                f"{f' ({exc})' if exc else ''}, resending"
            )
            resend = True
        else:
            try:
                resend = self._on_failed(out, exc)
            except Exception as e:
                self.logger.error(f"Sender {self.name}: on_failed failed: {e}; resending")
                resend = True
        if self._closed:
            self._window.release()  # stays unacked: the owner can still save it
            return
        if resend:
            # Same slot, so nothing newer overtakes it; same object, same message_id.
            asyncio.get_running_loop().call_later(self._retry_delay, self._submit, out)
            return
        entry = self._unacked.pop(id(out), None)
        self._finish_items(entry.nitems if entry else 0)
        self._window.release()

    def _finish_items(self, n: int) -> None:
        for _ in range(n):
            self.outbox.task_done()
