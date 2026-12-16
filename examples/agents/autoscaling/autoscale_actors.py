"""ActorPool autoscaling experiment: send bursts of slow calls through a pool and record how
many actors it runs over time, then plot it (``actors_vs_time.png`` next to this file).

Run: python autoscale_actors.py
"""

import asyncio
import csv
import os
import shutil
import uuid

from actors import TestActor

from ensemble_launcher import EnsembleLauncher
from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.config import LauncherConfig, PolicyConfig, SystemConfig
from ensemble_launcher.ensemble.actor_pool import ActorPool, AutoscaleConfig
from ensemble_launcher.loop import run
from ensemble_launcher.orchestrator import ClusterClient

HERE = os.path.dirname(os.path.abspath(__file__))
NCPUS = os.cpu_count() or 12
MAX_ACTORS = NCPUS - 1  # the pool itself takes one CPU
CALL_SECONDS = 10.0
IDLE_TIMEOUT = 5.0
SAMPLE_INTERVAL = 0.5


async def experiment(ckpt_dir: str):
    """Returns [(t, ready, starting, retiring)] and the burst marks [(t, label)]."""
    transport = transport_registry.get("zmq")["transport"]()
    secret = uuid.uuid4().hex
    server, client_conn = transport.create_child_pipe("creator", secret, "pool", secret)
    pool = ActorPool(
        name="pool",
        client_conn=client_conn,
        actor_class=TestActor,
        actor_kwargs={},
        task_kwargs={"nnodes": 1, "ppn": 1},  # each child's task
        checkpoint_dir=ckpt_dir,
        autoscale=AutoscaleConfig(min_actors=1, max_actors=MAX_ACTORS, idle_timeout=IDLE_TIMEOUT),
    )
    pool_id = f"pool:{secret}"
    handle = ActorPool.create_handle(server, default_target_id=pool_id, actor_class=TestActor)

    samples, marks = [], []
    loop = asyncio.get_running_loop()

    with ClusterClient(checkpoint_dir=ckpt_dir, checkpoint_timeout=600) as cluster:
        pool_future = cluster.submit(pool.create_task("pool-task", 1, 1))
        await handle.open()
        count_task = None
        try:
            await asyncio.wait_for(handle.wait_actor_ready(pool_id), timeout=120.0)
            t0 = loop.time()

            async def count_actors():
                while True:
                    status = await handle.get_status()
                    samples.append(
                        (
                            loop.time() - t0,
                            len(status["ready"]),
                            len(status["starting"]),
                            len(status["retiring"]),
                        )
                    )
                    await asyncio.sleep(SAMPLE_INTERVAL)

            async def burst(n: int):
                marks.append((loop.time() - t0, f"{n} calls"))
                await asyncio.gather(*(handle.act(CALL_SECONDS) for _ in range(n)))

            async def wait_for_size(n: int, timeout: float):
                deadline = loop.time() + timeout
                while loop.time() < deadline:
                    if samples and samples[-1][1:] == (n, 0, 0):
                        return
                    await asyncio.sleep(SAMPLE_INTERVAL)

            count_task = asyncio.create_task(count_actors())
            await asyncio.sleep(2.0)
            await burst(MAX_ACTORS)  # scale up to the max
            await wait_for_size(1, timeout=60.0)  # idle: back to min_actors
            await burst(MAX_ACTORS // 2)  # a smaller burst
            await wait_for_size(1, timeout=60.0)
            await asyncio.sleep(2.0)
        finally:
            if count_task is not None:
                count_task.cancel()
                await asyncio.gather(count_task, return_exceptions=True)
            try:
                await asyncio.wait_for(handle.stop(), timeout=60.0)
            finally:
                await handle.close()
        # The pool task returns once the pool has stopped.
        await asyncio.wait_for(asyncio.wrap_future(pool_future), timeout=60.0)
    return samples, marks


def plot(samples, marks, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [s[0] for s in samples]
    ready = [s[1] for s in samples]
    total = [s[1] + s[2] + s[3] for s in samples]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.step(t, total, where="post", label="ready + starting + retiring", color="#9aa5b1")
    ax.step(t, ready, where="post", label="ready", color="#1f6feb", linewidth=2)
    for tm, label in marks:
        ax.axvline(tm, color="#d1242f", linestyle=":", linewidth=1)
        ax.text(tm, MAX_ACTORS + 0.3, label, color="#d1242f", fontsize=8, ha="left")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("actors")
    ax.set_ylim(0, MAX_ACTORS + 1.2)
    ax.set_title(
        f"ActorPool autoscaling ({CALL_SECONDS:.0f} s calls, idle_timeout {IDLE_TIMEOUT:.0f} s)"
    )
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ckpt_dir = os.path.join(os.getcwd(), f".ckpt_{uuid.uuid4().hex}")
    os.makedirs(ckpt_dir, exist_ok=True)
    el = EnsembleLauncher(
        ensemble_file={},
        system_config=SystemConfig(name="local", cpus=list(range(NCPUS)), ncpus=NCPUS),
        launcher_config=LauncherConfig(
            cluster=True,  # serve until stopped; without it an empty run ends at once
            master_logs=True,
            worker_logs=True,
            policy_config=PolicyConfig(nlevels=0),
            checkpoint_dir=ckpt_dir,
        ),
    )
    el.start(wait_time=5.0)
    try:
        samples, marks = run(experiment(ckpt_dir))
    finally:
        el.stop()
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    with open(os.path.join(HERE, "actors_vs_time.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "ready", "starting", "retiring"])
        writer.writerows(samples)
    plot(samples, marks, os.path.join(HERE, "actors_vs_time.png"))
    print(f"{len(samples)} samples; plot: {os.path.join(HERE, 'actors_vs_time.png')}")


if __name__ == "__main__":
    main()
