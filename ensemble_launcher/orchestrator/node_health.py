"""Head-node health check: is a node fit to run a child?

A master checks only its children's head nodes (the node it launches each child on); each
child does the same for its own children, so the whole tree is covered without any one
master touching every node. The check is one command per node -- ssh by default, never an
mpiexec, so it adds no launcher load, and a bad node can't fail the check of a good one.
The command runs `node_check` on the node with this interpreter: imports, a TCP connect
back to this master's heartbeat address, free memory.

A node is bad if the command fails, reports a failed check, or doesn't finish within the
timeout (a slow node).
"""

import asyncio
import base64
import json
import logging
import math
import os
import shlex
import signal
import socket
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import node_check

DEFAULT_CMD = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout={timeout}",
    "-o",
    "StrictHostKeyChecking=no",
    "{host}",
    "{command}",
]

_SCRIPT_B64 = base64.b64encode(Path(node_check.__file__).read_bytes()).decode("ascii")


def remote_command(
    address: Optional[str],
    slow_import: float,
    min_mem_frac: float,
    modules: str = node_check.DEFAULT_MODULES,
    python: Optional[str] = None,
) -> str:
    """The shell command that runs the check on a node (base64 inside, so no quoting
    problems in the remote shell)."""
    bootstrap = f"import base64;exec(base64.b64decode('{_SCRIPT_B64}'))"
    return shlex.join(
        [
            python or sys.executable,
            "-c",
            bootstrap,
            address or "-",
            str(slow_import),
            str(min_mem_frac),
            modules,
        ]
    )


def is_local(host: str) -> bool:
    """Whether ``host`` is this machine (never checked: we are running on it)."""
    short = host.split(".")[0]
    return host in ("localhost", "127.0.0.1") or short == socket.gethostname().split(".")[0]


def _reason(rc: Optional[int], out: bytes, err: bytes) -> Optional[str]:
    """None if the node passed, else why not."""
    report = None
    for line in reversed(out.decode(errors="replace").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                report = json.loads(line)
            except ValueError:
                continue
            break
    if rc == 0 and report is not None and report.get("ok"):
        return None
    if report is not None and report.get("failed"):
        return "; ".join(f"{k}: {v}" for k, v in report["failed"].items())
    tail = err.decode(errors="replace").strip().splitlines()[-3:]
    return f"check exited with {rc}" + (f": {' | '.join(tail)}" if tail else "")


async def check_node(
    host: str,
    command: str,
    timeout: float,
    cmd_template: Optional[List[str]] = None,
) -> Optional[str]:
    """Run the check on one node. Returns None if it is healthy, else the reason."""
    template = cmd_template or DEFAULT_CMD
    args = [
        part.format(host=host, timeout=max(1, math.ceil(timeout)), command=command)
        for part in template
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # its own process group, so a timeout kills it all
        )
    except OSError as e:
        return f"could not run the check: {e}"
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        return f"no answer within {timeout}s (slow or dead)"
    return _reason(proc.returncode, out, err)


async def probe_nodes(
    nodes: Iterable[str],
    *,
    address: Optional[str] = None,
    timeout: float = 15.0,
    cmd_template: Optional[List[str]] = None,
    max_concurrent: int = 32,
    slow_import: float = 10.0,
    min_mem_frac: float = 0.1,
    modules: str = node_check.DEFAULT_MODULES,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, str]:
    """Check each node (at most ``max_concurrent`` at once). Returns ``{bad node: reason}``.

    ``address`` (``host:port``) is where a child on the node would connect: the check opens
    a TCP connection to it. Local nodes are not checked.
    """
    logger = logger or logging.getLogger(__name__)
    hosts = [n for n in dict.fromkeys(nodes) if not is_local(n)]
    if not hosts:
        return {}
    command = remote_command(address, slow_import, min_mem_frac, modules)
    sem = asyncio.Semaphore(max(1, max_concurrent))

    async def one(host: str):
        async with sem:
            return host, await check_node(host, command, timeout, cmd_template)

    bad = {}
    for host, reason in await asyncio.gather(*(one(h) for h in hosts)):
        if reason is not None:
            logger.warning(f"Node {host} failed its health check: {reason}")
            bad[host] = reason
    logger.info(f"Health check: {len(hosts) - len(bad)}/{len(hosts)} node(s) healthy")
    return bad
