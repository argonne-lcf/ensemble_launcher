import logging
import os
import random
import signal
import socket
import time
import uuid

import pytest
from utils import echo_sleep

from ensemble_launcher import EnsembleLauncher
from ensemble_launcher.config import (
    LauncherConfig,
    MPIConfig,
    PolicyConfig,
    SystemConfig,
)
from ensemble_launcher.ensemble import Task
from ensemble_launcher.orchestrator import ClusterClient

pytestmark = pytest.mark.core


def _make_tasks(n: int):
    return {
        f"task-{i}": Task(
            task_id=f"task-{i}",
            nnodes=1,
            ppn=1,
            executable=echo_sleep,
            args=(f"task-{i}", 5.0),
        )
        for i in range(n)
    }


# ---------------------------------------------------------------------------
# Cluster mode — start() + ClusterClient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM], ids=["sigkill", "sigterm"])
def test_el_fault_tolerance(sig):
    """main.m0 dies mid-run -- SIGKILL, or SIGTERM, which a node with a parent takes as a
    KILL -- and every task still comes back."""
    ckpt_dir = os.path.join("/tmp", f"ckpt_{str(uuid.uuid4())}")
    os.makedirs(ckpt_dir, exist_ok=True)
    tasks = _make_tasks(120)

    el = EnsembleLauncher(
        ensemble_file={},
        system_config=SystemConfig(name="local", ncpus=12, cpus=list(range(12))),
        launcher_config=LauncherConfig(
            task_executor_name="async_processpool",
            child_executor_name="async_mpi",
            comm_name="async_zmq",
            policy_config=PolicyConfig(nlevels=2, nchildren=2),
            return_stdout=True,
            worker_logs=True,
            master_logs=True,
            mpi_config=MPIConfig(flavor="test"),
            cluster=True,
            checkpoint_dir=ckpt_dir,
            report_interval=1.0,
            children_scheduler_policy="simple_split_children_policy",
            log_level=logging.INFO,
            heartbeat_dead_threshold=5.0,
            heartbeat_interval=0.5,
            task_flush_interval=0.5,
            result_flush_interval=0.5,
        ),
        Nodes=[socket.gethostname()],
    )

    el.start()
    time.sleep(10.0)

    results = {}
    with ClusterClient(checkpoint_dir=ckpt_dir, node_id="global") as client:
        futures = {task_id: client.submit(task) for task_id, task in tasks.items()}

        # Kill main.m0 node
        import json

        time.sleep(random.randint(0, 15))
        fname = os.path.join(ckpt_dir, "main", "m0", "main.m0_meta.json")
        while True:
            if os.path.exists(fname):
                break
            time.sleep(0.5)
        with open(fname, "r") as f:
            meta_data = json.load(f)
            pid = meta_data.get("pid", None)
            hostname = meta_data.get("hostname", None)

            if pid is not None and hostname in socket.gethostname():
                os.kill(pid, sig)

        for task_id, fut in futures.items():
            r = fut.result(timeout=300.0)
            results[task_id] = r.split(",")[0].strip() if isinstance(r, str) else r

    el.stop()

    assert len(results) == len(tasks)


if __name__ == "__main__":
    test_el_fault_tolerance(signal.SIGKILL)
    print("All tests passed")
