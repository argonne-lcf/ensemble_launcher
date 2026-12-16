"""ActorPool autoscaling with vLLM engines: send bursts of generate calls through a pool of
`PrivateVLLMInference` actors and record how many engines it runs over time, then plot it
(``actors_vs_time.png`` / ``.csv`` in ``OUTPUT_DIR``).

Everything comes from the environment (set by ``sub_inference_aurora.sh``):

    MODEL              model name, e.g. meta-llama/Llama-3.1-8B-Instruct (required)
    HF_HOME            dir holding hub/models--*/ (the actor's cache_dir; required)
    VLLM_CACHE_ROOT    prebuilt vLLM model-info cache; reused when set
    TP_SIZE            tensor parallel size (1)
    DATA_TYPE          bfloat16
    BATCH_SIZE         vLLM max_num_seqs (16)
    MAX_OUTPUT_TOKENS  128
    ENGINES_PER_NODE   pool's max_actors per node (-1: GPUs per node // TP_SIZE)
    IDLE_TIMEOUT       seconds an extra engine stays idle before it is retired (30)
    OUTPUT_DIR         where the csv and png go (cwd)
"""

import asyncio
import csv
import os
import shutil
import sys
import time
import uuid

from ensemble_launcher import EnsembleLauncher
from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.config import aurora_config, polaris_config
from ensemble_launcher.ensemble.actor_pool import ActorPool, AutoscaleConfig
from ensemble_launcher.helper_functions import get_gpus, get_nodes
from ensemble_launcher.inference import PrivateVLLMInference, default_inference_launcher_config
from ensemble_launcher.loop import run
from ensemble_launcher.orchestrator import ClusterClient

MODEL = os.environ["MODEL"]
CACHE_DIR = os.environ["HF_HOME"]
VLLM_CACHE_ROOT = os.environ.get("VLLM_CACHE_ROOT")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
DATA_TYPE = os.environ.get("DATA_TYPE", "bfloat16")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "128"))
ENGINES_PER_NODE = int(os.environ.get("ENGINES_PER_NODE", "-1"))
IDLE_TIMEOUT = float(os.environ.get("IDLE_TIMEOUT", "30"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.getcwd())

PROMPT = "What is the capital of France? Explain about the city."  # every call sends it
SAMPLE_INTERVAL = 1.0
ENGINE_READY_TIMEOUT = 600.0  # loading one engine
SCALE_DOWN_TIMEOUT = IDLE_TIMEOUT + 120.0


async def experiment(ckpt_dir: str, max_actors: int, cpus_per_engine: int):
    """Returns [(t, ready, starting, retiring)], the burst marks [(t, label)], and the number
    of calls that failed."""
    transport = transport_registry.get("zmq")["transport"]()
    secret = uuid.uuid4().hex
    server, client_conn = transport.create_child_pipe(
        "creator", secret, "pool", secret, req_res=True
    )
    pool = ActorPool(
        name="pool",
        client_conn=client_conn,
        actor_class=PrivateVLLMInference,
        actor_kwargs={
            "model": MODEL,
            "cache_dir": CACHE_DIR,
            "use_cached_modelinfo": VLLM_CACHE_ROOT is not None,
            "model_info_cache": VLLM_CACHE_ROOT,
            "llm_kwargs": {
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
        autoscale=AutoscaleConfig(min_actors=1, max_actors=max_actors, idle_timeout=IDLE_TIMEOUT),
        child_ready_timeout=ENGINE_READY_TIMEOUT,
    )
    pool_id = f"pool:{secret}"
    handle = ActorPool.create_handle(
        server, default_target_id=pool_id, actor_class=PrivateVLLMInference
    )
    sampling_params = {"max_tokens": MAX_OUTPUT_TOKENS}

    samples, marks = [], []
    failed = 0
    loop = asyncio.get_running_loop()

    with ClusterClient(checkpoint_dir=ckpt_dir, checkpoint_timeout=600) as cluster:
        pool_future = cluster.submit(pool.create_task("pool-task", 1, 1))
        await handle.open()
        count_task = None
        try:
            # The pool is ready once its first engine is.
            tic = time.perf_counter()
            await asyncio.wait_for(
                handle.wait_actor_ready(pool_id), timeout=ENGINE_READY_TIMEOUT + 120.0
            )
            print(f"Pool ready in {time.perf_counter() - tic:.1f} s", flush=True)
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
                nonlocal failed
                marks.append((loop.time() - t0, f"{n} calls"))
                tic = time.perf_counter()
                results = await asyncio.gather(
                    *(handle.generate(PROMPT, sampling_params=sampling_params) for _ in range(n)),
                    return_exceptions=True,
                )
                errors = [r for r in results if isinstance(r, BaseException)]
                failed += len(errors)
                print(
                    f"{n} calls in {time.perf_counter() - tic:.1f} s, {len(errors)} failed",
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
                print(f"pool did not get back to {n} actor(s) in {timeout:.0f} s", flush=True)

            count_task = asyncio.create_task(count_actors())
            await asyncio.sleep(5.0)
            await burst(max_actors)  # scale up to the max
            await wait_for_size(1, timeout=SCALE_DOWN_TIMEOUT)  # idle: back to min_actors
            await burst(max(max_actors // 2, 1))  # a smaller burst
            await wait_for_size(1, timeout=SCALE_DOWN_TIMEOUT)
            await asyncio.sleep(5.0)
        finally:
            if count_task is not None:
                count_task.cancel()
                await asyncio.gather(count_task, return_exceptions=True)
            try:
                await asyncio.wait_for(handle.stop(), timeout=180.0)
            finally:
                await handle.close()
        # The pool task returns once the pool has stopped.
        await asyncio.wait_for(asyncio.wrap_future(pool_future), timeout=120.0)
    return samples, marks, failed


def plot(samples, marks, max_actors: int, path: str):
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
        ax.text(tm, max_actors + 0.3, label, color="#d1242f", fontsize=8, ha="left")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("vLLM engines")
    ax.set_ylim(0, max_actors * 1.1 + 1)
    ax.set_title(
        f"{MODEL}, TP {TP_SIZE}: ActorPool autoscaling (idle_timeout {IDLE_TIMEOUT:.0f} s)"
    )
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
        f"{len(nodes)} nodes x {len(gpus)} GPUs ({gpu_type}); pool of 1..{max_actors} engines; "
        f"{MODEL}, TP {TP_SIZE}, batch {BATCH_SIZE}",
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
        samples, marks, failed = run(experiment(ckpt_dir, max_actors, cpus_per_engine))
    finally:
        el.stop()
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "actors_vs_time.csv")
    png_path = os.path.join(OUTPUT_DIR, "actors_vs_time.png")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "ready", "starting", "retiring"])
        writer.writerows(samples)
    plot(samples, marks, max_actors, png_path)
    print(f"{len(samples)} samples, {failed} failed calls; plot: {png_path}", flush=True)


if __name__ == "__main__":
    main()
