"""Stopping a cluster leaves no process behind: not a master, worker, HB process, IO process
or pool process -- and no scratch directory."""

import glob
import os
import shutil
import socket
import subprocess
import time
import uuid

import pytest
from utils import echo_sleep

from ensemble_launcher import EnsembleLauncher
from ensemble_launcher.config import LauncherConfig, MPIConfig, PolicyConfig, SystemConfig
from ensemble_launcher.ensemble import Task
from ensemble_launcher.orchestrator import ClusterClient

pytestmark = pytest.mark.core

NODES = ["main", "main.m0", "main.m1", "main.m0.w0", "main.m0.w1", "main.m1.w0", "main.m1.w1"]


def _process_table():
    """{pid: (ppid, state)} for every process on this machine."""
    out = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,stat="], capture_output=True, text=True, check=True
    ).stdout
    table = {}
    for line in out.splitlines():
        pid, ppid, stat = line.split(None, 2)
        table[int(pid)] = (int(ppid), stat)
    return table


def _descendants(root: int):
    table = _process_table()
    children = {}
    for pid, (ppid, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    found, todo = set(), [root]
    while todo:
        for c in children.get(todo.pop(), []):
            if c not in found:
                found.add(c)
                todo.append(c)
    return found


def _alive(pids):
    """Those of ``pids`` still running (a zombie has exited: it only waits to be reaped)."""
    table = _process_table()
    return {p for p in pids if p in table and not table[p][1].startswith("Z")}


def _wait_for_nodes(ckpt_dir, timeout=120.0):
    deadline = time.time() + timeout
    paths = [os.path.join(ckpt_dir, *n.split("."), f"{n}_meta.json") for n in NODES]
    while time.time() < deadline:
        if all(os.path.exists(p) for p in paths):
            return
        time.sleep(0.5)
    missing = [n for n, p in zip(NODES, paths) if not os.path.exists(p)]
    raise AssertionError(f"nodes never came up: {missing}")


@pytest.mark.parametrize("child_executor", ["async_mpi", "async_processpool"])
def test_cluster_stop_cleans_up_every_process(child_executor):
    ckpt_dir = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    os.makedirs(ckpt_dir, exist_ok=True)
    tmp_before = set(glob.glob(".mpi_tmp_*"))
    pids = set()
    el = EnsembleLauncher(
        ensemble_file={},
        system_config=SystemConfig(name="local", ncpus=8, cpus=list(range(8))),
        launcher_config=LauncherConfig(
            task_executor_name="async_processpool",
            child_executor_name=child_executor,
            policy_config=PolicyConfig(nlevels=2, nchildren=2),
            mpi_config=MPIConfig(flavor="test"),
            cluster=True,
            checkpoint_dir=ckpt_dir,
            comm_io_process=True,  # IO processes too
            master_logs=True,
            worker_logs=True,
            log_dir=ckpt_dir + "_logs",  # not inside: discovery reads every dir there as a node
            heartbeat_interval=0.5,
            report_interval=1.0,
            result_flush_interval=0.5,
        ),
        Nodes=[socket.gethostname()],
    )
    try:
        el.start()
        _wait_for_nodes(ckpt_dir)
        # Run a few tasks, so every worker's pool is up as well.
        with ClusterClient(checkpoint_dir=ckpt_dir, node_id="global") as client:
            futures = [
                client.submit(
                    Task(
                        task_id=f"t{i}", nnodes=1, ppn=1, executable=echo_sleep, args=(f"t{i}", 0.1)
                    )
                )
                for i in range(16)
            ]
            for f in futures:
                f.result(timeout=120)
        # The launcher and everything under it (not the test's own helpers).
        launcher = el._launcher_process.pid
        pids = _descendants(launcher) | {launcher}
        assert len(pids) >= len(NODES), f"expected the whole tree, found {len(pids)}"

        t0 = time.time()
        el.stop()
        print(f"el.stop() took {time.time() - t0:.1f}s")

        deadline = time.time() + 60
        while _alive(pids) and time.time() < deadline:
            time.sleep(0.5)
        left = _alive(pids)
        if left:
            ps = subprocess.run(
                ["ps", "-o", "pid,ppid,stat,command", "-p", ",".join(map(str, left))],
                capture_output=True,
                text=True,
            ).stdout
            pytest.fail(f"{len(left)} process(es) left after stop:\n{ps}")
        assert set(glob.glob(".mpi_tmp_*")) - tmp_before == set(), "scratch dirs left"
    finally:
        for p in _alive(pids):
            try:
                os.kill(p, 9)
            except OSError:
                pass
        if not os.environ.get("EL_KEEP_CKPT"):
            shutil.rmtree(ckpt_dir, ignore_errors=True)
