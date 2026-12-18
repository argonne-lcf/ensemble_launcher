import asyncio
import logging
import os
import uuid

from agents import JokeGenerationAgent, JokeSelectionAgent
from utils import start_el

from ensemble_launcher.comm.pipe import transport_registry
from ensemble_launcher.inference import OnlineVLLMInference

logging.basicConfig(level=logging.INFO)


async def main():
    client, el = start_el()

    model = "Qwen/Qwen3-0.6B"
    model_cache = os.environ.get("HF_HOME", None)
    transport = transport_registry.get("zmq")["transport"]()
    secret = uuid.uuid4().hex

    # Every actor dials a server owned by whoever calls it (fan-out): this script owns the
    # LLM's and the selector's servers; the selector owns the generator's.
    llm_server, llm_conn = transport.create_child_pipe("main-llm", secret, "vllm", secret)
    sel_server, sel_conn = transport.create_child_pipe("main-sel", secret, "selector", secret)
    gen_server, gen_conn = transport.create_child_pipe("sel-gen", secret, "generator", secret)

    ## Start local vllm
    llm = OnlineVLLMInference(
        name="vllm",
        conn=llm_conn,
        model=model,
        cache_dir=model_cache,
        server_args={"port": 9000},
    )
    client.submit(llm.create_task(task_id="llm", nnodes=1, ppn=1, ngpus_per_process=1))

    llm_handle = OnlineVLLMInference.create_handle(llm_server, default_actor_id=f"vllm:{secret}")
    await llm_handle.open()
    llm_address = await llm_handle.get_address()
    ##
    remote_model = "Qwen/Qwen3-4B"
    remote_llm_address = "10.0.0.96:8192"

    # Start Generation Agent
    generator = JokeGenerationAgent(
        name="generator", conn=gen_conn, llm_address=llm_address, llm_model=model
    )
    client.submit(generator.create_task(task_id="generator", nnodes=1, ppn=1))

    ## Start Selection Agent; it opens its handle on the generator in its own process.
    # (gen_server binds on this host: fine here, where everything runs on one node.)
    generator_handle = JokeGenerationAgent.create_handle(
        gen_server, default_actor_id=f"generator:{secret}"
    )
    selector = JokeSelectionAgent(
        name="selector",
        conn=sel_conn,
        llm_address=remote_llm_address,
        llm_model=remote_model,
        generation_agent_handle=generator_handle,
    )
    selector_future = client.submit(selector.create_task(task_id="selector", nnodes=1, ppn=1))
    selector_handle = JokeSelectionAgent.create_handle(
        sel_server, default_actor_id=f"selector:{secret}", ready_timeout=60
    )
    try:
        await selector_handle.open()
        result = await selector_handle.invoke(
            "Generate 10 jokes and tell me the best one among those to me."
        )
        logging.info(f"Received {result} from selector")
        await selector_handle.stop()
    except Exception as e:
        logging.info(f"calling selector failed with exception {e}")
        logging.info(f"selector failed with error {selector_future.exception()}")
    finally:
        await selector_handle.close()

    await llm_handle.stop()
    await llm_handle.close()

    el.stop()


if __name__ == "__main__":
    asyncio.run(main())
