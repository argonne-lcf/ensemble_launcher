import signal
import threading

try:
    from uvloop import run as _run
except ImportError:
    from asyncio import run as _run

_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def run(main, **kwargs):
    """Run ``main`` on a new event loop (uvloop if installed), then put back the signal
    handlers it had before.

    uvloop leaves its own handler installed once the loop is closed, so a process that
    outlives the loop -- a pool process that ran a node -- would go on ignoring SIGTERM, and
    its parent would wait out its whole shutdown timeout before killing it.
    """
    if threading.current_thread() is not threading.main_thread():
        return _run(main, **kwargs)
    saved = {s: signal.getsignal(s) for s in _SIGNALS}
    try:
        return _run(main, **kwargs)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler if handler is not None else signal.SIG_DFL)
