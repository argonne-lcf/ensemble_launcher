"""OnlineVLLMPool autoscaling: vLLM OpenAI servers behind the pool's HTTP router. Sends bursts
of completions to the router, records how many servers the pool runs over time and how long
each new server takes from launch to serving, then plots it (``online_actors_vs_time.png``,
``online_actors_vs_time.csv`` and ``online_children.csv`` in ``OUTPUT_DIR``).

With ``STAGE_WEIGHTS=1`` the pool copies the model from the shared ``HF_HOME`` (Lustre) to
its own node's /tmp once, then to each new server's node (one MPI broadcast per batch of new
nodes) before starting the server there; ``STAGE_WEIGHTS=0``: every server reads Lustre.

Everything comes from the environment (set by ``sub_online_inference_aurora.sh``):

    MODEL              model name, e.g. meta-llama/Llama-3.1-8B-Instruct (required)
    HF_HOME            shared dir holding hub/models--*/ (the servers' cache_dir; required)
    VLLM_CACHE_ROOT    prebuilt vLLM model-info cache on every node; reused when set
    STAGE_WEIGHTS      1: copy the weights to each server's node first (1)
    NODE_LOCAL_CACHE   where staged weights go on each node (/tmp/model_cache)
    TP_SIZE            tensor parallel size (1)
    DATA_TYPE          bfloat16
    BATCH_SIZE         vLLM --max-num-seqs, and requests in flight per server (16)
    MAX_OUTPUT_TOKENS  128
    ENGINES_PER_NODE   pool's max_actors per node (-1: GPUs per node // TP_SIZE)
    IDLE_TIMEOUT       seconds an extra server stays idle before it is retired (30)
    OUTPUT_DIR         where the csv and png go (cwd)
"""

import asyncio
import csv
import os
import shutil
import sys
import time
import uuid

import aiohttp

from ensemble_launcher import EnsembleLauncher
from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.config import MPIConfig, aurora_config, polaris_config
from ensemble_launcher.ensemble.actor_pool import AutoscaleConfig
from ensemble_launcher.helper_functions import get_gpus, get_nodes
from ensemble_launcher.inference import (
    OnlineVLLMInference,
    OnlineVLLMPool,
    default_inference_launcher_config,
)
from ensemble_launcher.loop import run
from ensemble_launcher.orchestrator import ClusterClient

MODEL = os.environ["MODEL"]
CACHE_DIR = os.environ["HF_HOME"]
VLLM_CACHE_ROOT = os.environ.get("VLLM_CACHE_ROOT")
STAGE_WEIGHTS = os.environ.get("STAGE_WEIGHTS", "1") == "1"
NODE_LOCAL_CACHE = os.environ.get("NODE_LOCAL_CACHE", "/tmp/model_cache")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
DATA_TYPE = os.environ.get("DATA_TYPE", "bfloat16")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "128"))
ENGINES_PER_NODE = int(os.environ.get("ENGINES_PER_NODE", "-1"))
IDLE_TIMEOUT = float(os.environ.get("IDLE_TIMEOUT", "30"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.getcwd())

PROMPT = "What is the capital of France? Explain about the city."  # every request sends it
SAMPLE_INTERVAL = 1.0
SERVER_READY_TIMEOUT = 900.0  # the first server: pool copy + vLLM load
SCALE_DOWN_TIMEOUT = IDLE_TIMEOUT + 180.0


async def experiment(ckpt_dir: str, max_actors: int, cpus_per_engine: int):
    """Returns [(t, ready, starting, retiring)], the burst marks [(t, label)], the children
    [(name, t_launched, t_serving)], and the number of failed requests."""
    transport = transport_registry.get("zmq")["transport"]()
    secret = uuid.uuid4().hex
    server, client_conn = transport.create_child_pipe(
        "creator", secret, "pool", secret, req_res=True
    )
    pool = OnlineVLLMPool(
        name="pool",
        conn=client_conn,
        actor_class=OnlineVLLMInference,
        actor_kwargs={
            "model": MODEL,
            "cache_dir": CACHE_DIR,
            "use_cached_modelinfo": VLLM_CACHE_ROOT is not None,
            "model_info_cache": VLLM_CACHE_ROOT,
            "server_args": {
                "tensor_parallel_size": TP_SIZE,
                "enforce_eager": True,
                "max_model_len": 8192,
                "dtype": DATA_TYPE,
                "gpu_memory_utilization": 0.90,
                "max_num_seqs": BATCH_SIZE,
            },
        },
        task_kwargs={
            "nnodes": 1,
            "ppn": cpus_per_engine,
            "ngpus_per_process": TP_SIZE / cpus_per_engine,  # times ppn = TP_SIZE GPUs
        },
        checkpoint_dir=ckpt_dir,
        req_res=True,
        autoscale=AutoscaleConfig(
            min_actors=1,
            max_actors=max_actors,
            max_inflight_per_actor=BATCH_SIZE,  # HTTP requests in flight per server
            idle_timeout=IDLE_TIMEOUT,
        ),
        stage_weights=STAGE_WEIGHTS,
        node_local_cache=NODE_LOCAL_CACHE,
        mpi_config=MPIConfig(flavor="mpich"),
    )
    pool_id = f"pool:{secret}"
    handle = OnlineVLLMPool.create_handle(server, default_actor_id=pool_id)

    samples, marks = [], []
    launched, serving = {}, {}  # child name -> first time seen starting / ready
    failed = 0
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    with ClusterClient(checkpoint_dir=ckpt_dir, checkpoint_timeout=600) as cluster:
        pool_future = cluster.submit(pool.create_task("pool-task", 1, 1))
        await handle.open()
        count_task = None
        try:
            tic = time.perf_counter()
            await asyncio.wait_for(handle.wait_actor_ready(pool_id), timeout=300.0)
            router = await handle.get_address()
            url = f"http://{router}/v1/completions"
            print(f"Pool up in {time.perf_counter() - tic:.1f} s, router {router}", flush=True)

            async def count_actors():
                while True:
                    status = await handle.get_status()
                    now = loop.time() - t0
                    for name in status["starting"]:
                        launched.setdefault(name, now)
                    for name in status["ready"]:
                        launched.setdefault(name, now)
                        serving.setdefault(name, now)
                    samples.append(
                        (
                            now,
                            len(status["ready"]),
                            len(status["starting"]),
                            len(status["retiring"]),
                        )
                    )
                    await asyncio.sleep(SAMPLE_INTERVAL)

            count_task = asyncio.create_task(count_actors())
            deadline = loop.time() + SERVER_READY_TIMEOUT
            while not serving:
                if loop.time() > deadline:
                    raise TimeoutError(f"no server ready in {SERVER_READY_TIMEOUT:.0f} s")
                await asyncio.sleep(SAMPLE_INTERVAL)
            print(f"First server serving in {time.perf_counter() - tic:.1f} s", flush=True)

            http = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=0),
                timeout=aiohttp.ClientTimeout(total=1800.0),
            )

            async def complete():
                body = {"model": MODEL, "prompt": PROMPT, "max_tokens": MAX_OUTPUT_TOKENS}
                async with http.post(url, json=body) as r:
                    if r.status != 200:
                        raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:200]}")
                    return await r.json()

            async def burst(n: int):
                nonlocal failed
                marks.append((loop.time() - t0, f"{n} requests"))
                tic = time.perf_counter()
                results = await asyncio.gather(
                    *(complete() for _ in range(n)), return_exceptions=True
                )
                errors = [r for r in results if isinstance(r, BaseException)]
                failed += len(errors)
                print(
                    f"{n} requests in {time.perf_counter() - tic:.1f} s, {len(errors)} failed",
                    flush=True,
                )
                for e in errors[:3]:
                    print(f"  {e!r}", flush=True)

            async def wait_for_size(n: int, timeout: float):
                deadline = loop.time() + timeout
                while loop.time() < deadline:
                    if samples and samples[-1][1:] == (n, 0, 0):
                        return
                    await asyncio.sleep(SAMPLE_INTERVAL)
                print(f"pool did not get back to {n} server(s) in {timeout:.0f} s", flush=True)

            try:
                await asyncio.sleep(5.0)
                await burst(max_actors * BATCH_SIZE * 2)  # enough to scale to the max
                await wait_for_size(1, timeout=SCALE_DOWN_TIMEOUT)  # idle: back to min_actors
                await burst(max(max_actors // 2, 1) * BATCH_SIZE * 2)  # half: staged nodes reused
                await wait_for_size(1, timeout=SCALE_DOWN_TIMEOUT)
                await asyncio.sleep(5.0)
            finally:
                await http.close()
        finally:
            if count_task is not None:
                count_task.cancel()
                await asyncio.gather(count_task, return_exceptions=True)
            try:
                await asyncio.wait_for(handle.stop(), timeout=300.0)
            finally:
                await handle.close()
        await asyncio.wait_for(asyncio.wrap_future(pool_future), timeout=120.0)
    children = [(name, launched[name], serving.get(name)) for name in launched]
    return samples, marks, children, failed


def plot(samples, marks, max_actors: int, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [s[0] for s in samples]
    ready = [s[1] for s in samples]
    total = [s[1] + s[2] + s[3] for s in samples]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.step(t, total, where="post", label="ready + starting + retiring", color="#9aa5b1")
    ax.step(t, ready, where="post", label="ready (serving)", color="#1f6feb", linewidth=2)
    for tm, label in marks:
        ax.axvline(tm, color="#d1242f", linestyle=":", linewidth=1)
        ax.text(tm, max_actors + 0.3, label, color="#d1242f", fontsize=8, ha="left")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("vLLM servers")
    ax.set_ylim(0, max_actors * 1.1 + 1)
    staging = "weights staged to node /tmp" if STAGE_WEIGHTS else "weights read from Lustre"
    ax.set_title(f"{MODEL}, TP {TP_SIZE}: OnlineVLLMPool autoscaling ({staging})")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    nodes = get_nodes()
    gpus, gpu_type = get_gpus()
    if not gpus:
        sys.exit("No GPUs found")
    engines_per_node = len(gpus) // TP_SIZE if ENGINES_PER_NODE == -1 else ENGINES_PER_NODE
    max_actors = engines_per_node * len(nodes)
    print(
        f"{len(nodes)} nodes x {len(gpus)} GPUs ({gpu_type}); pool of 1..{max_actors} servers; "
        f"{MODEL}, TP {TP_SIZE}, batch {BATCH_SIZE}; stage_weights={STAGE_WEIGHTS}",
        flush=True,
    )

    ckpt_dir = os.path.join(os.getcwd(), f".ckpt_{uuid.uuid4().hex}")
    os.makedirs(ckpt_dir, exist_ok=True)
    if gpu_type == "intel":
        system_config, cpus_per_engine = aurora_config, 8
        launcher_config = default_inference_launcher_config(len(nodes), ckpt_dir)
    elif gpu_type == "nvidia":
        system_config, cpus_per_engine = polaris_config, 4
        launcher_config = default_inference_launcher_config(
            len(nodes), ckpt_dir, gpu_selector="CUDA_VISIBLE_DEVICES"
        )
    else:
        sys.exit(f"Unknown GPU type {gpu_type!r}: needs a system config")

    el = EnsembleLauncher(
        ensemble_file={}, system_config=system_config, launcher_config=launcher_config
    )
    tic = time.perf_counter()
    el.start(wait_time=5.0)
    print(f"EnsembleLauncher started in {time.perf_counter() - tic:.1f} s", flush=True)
    try:
        samples, marks, children, failed = run(experiment(ckpt_dir, max_actors, cpus_per_engine))
    finally:
        el.stop()
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "online_actors_vs_time.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "ready", "starting", "retiring"])
        writer.writerows(samples)
    with open(os.path.join(OUTPUT_DIR, "online_children.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["child", "t_launched", "t_serving", "launch_to_serving_s"])
        for name, t_l, t_s in children:
            writer.writerow(
                [
                    name,
                    f"{t_l:.1f}",
                    "" if t_s is None else f"{t_s:.1f}",
                    "" if t_s is None else f"{t_s - t_l:.1f}",
                ]
            )
    png_path = os.path.join(OUTPUT_DIR, "online_actors_vs_time.png")
    plot(samples, marks, max_actors, png_path)

    times = sorted(t_s - t_l for _, t_l, t_s in children if t_s is not None)
    if times:
        print(
            f"launch -> serving over {len(times)} servers: min {times[0]:.0f} s, "
            f"median {times[len(times) // 2]:.0f} s, max {times[-1]:.0f} s "
            f"(sampled every {SAMPLE_INTERVAL:.0f} s)",
            flush=True,
        )
    print(f"{len(samples)} samples, {failed} failed requests; plot: {png_path}", flush=True)


if __name__ == "__main__":
    main()
