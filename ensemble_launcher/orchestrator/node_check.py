"""The check a master runs on a child's head node before trusting it (see `node_health`).

Standard library only, and no package imports: its source is sent to the node and run with
``python -c``, so it must work on its own. Run by hand on a node with::

    python -m ensemble_launcher.orchestrator.node_check <host:port|-> [slow_import] [min_mem_frac] [modules]

Prints one JSON line, ``{"ok": bool, "host": ..., "failed": {check: reason}}``, and exits 1
if any check failed:

- ``import``: the modules a child imports load, and not slower than ``slow_import`` seconds
  (a hung or slow shared filesystem fails here).
- ``connect``: a TCP connection to ``host:port`` -- the master's heartbeat address, the one
  the child would connect to. ``-`` skips it.
- ``memory``: at least ``min_mem_frac`` of the node's memory is available (Linux only).
"""

import json
import socket
import sys
import time

DEFAULT_MODULES = "ensemble_launcher,zmq,numpy"
CONNECT_TIMEOUT = 5.0


def _check_import(modules, slow_import):
    start = time.perf_counter()
    try:
        for name in modules:
            __import__(name)
    except BaseException as e:  # a broken environment can raise anything
        return f"{type(e).__name__}: {e}"
    took = time.perf_counter() - start
    if took > slow_import:
        return f"slow: imports took {took:.1f}s (limit {slow_import}s)"
    return None


def _check_connect(address):
    host, _, port = address.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=CONNECT_TIMEOUT).close()
    except (OSError, ValueError) as e:
        return f"cannot connect to {address}: {e}"
    return None


def _check_memory(min_mem_frac):
    try:
        with open("/proc/meminfo") as f:
            info = {}
            for line in f:
                key, _, rest = line.partition(":")
                info[key] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        return None  # not Linux: nothing to check
    total, avail = info.get("MemTotal"), info.get("MemAvailable")
    if not total or avail is None:
        return None
    if avail / total < min_mem_frac:
        return f"only {avail / total:.0%} of memory available (need {min_mem_frac:.0%})"
    return None


def main(argv):
    address = argv[0] if argv else "-"
    slow_import = float(argv[1]) if len(argv) > 1 else 10.0
    min_mem_frac = float(argv[2]) if len(argv) > 2 else 0.1
    modules = (argv[3] if len(argv) > 3 else DEFAULT_MODULES).split(",")

    failed = {}
    reason = _check_import([m for m in modules if m], slow_import)
    if reason:
        failed["import"] = reason
    if address != "-":
        reason = _check_connect(address)
        if reason:
            failed["connect"] = reason
    reason = _check_memory(min_mem_frac)
    if reason:
        failed["memory"] = reason

    print(
        json.dumps({"ok": not failed, "host": socket.gethostname(), "failed": failed}), flush=True
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
