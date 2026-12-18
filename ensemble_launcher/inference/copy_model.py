"""Copy HuggingFace model weights (``{cache}/hub/models--{org}--{name}``) between nodes.

- `sync_to_root`: shared filesystem -> this node's local disk (``rsync``, or ``dsync``).
- `scatter_from_root` / `ascatter_to_hosts`: one node's local copy -> other nodes' local disk,
  with one MPI job (`_scatter_fn`): rank 0 reads the files and broadcasts them in chunks; one
  rank per other node writes them. `ascatter_to_hosts` names the hosts, so rank 0 is on the
  source node; it is what `OnlineVLLMPool` uses to seed new servers.
"""

import asyncio
import math
import os
import subprocess
import sys
from logging import Logger
from typing import TYPE_CHECKING, List, Literal, Optional, get_args

if TYPE_CHECKING:
    from ensemble_launcher.config import MPIConfig

SyncTool = Literal["rsync", "dsync"]


def _model_dir(cache: str, model: str) -> str:
    return os.path.join(cache, "hub", f"models--{model.replace('/', '--')}")


def _check_sync_tool(tool: str) -> None:
    if tool not in get_args(SyncTool):
        raise ValueError(f"sync tool must be one of {get_args(SyncTool)}, not {tool!r}")


def _tail(text: str, n: int = 2000) -> str:
    return text[-n:] if text else ""


def _scatter_fn(
    node_local_cache: str,
    model: str,
    chunk_size: int,
    ppn: int = 1,
    cache_modelinfo: bool = False,
    node_local_vllm_cache: Optional[str] = None,
):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    my_rank = comm.rank

    my_color = my_rank % ppn
    sub_comm = comm.Split(color=my_color, key=my_rank // ppn)
    sub_rank = sub_comm.rank
    is_node_lead = my_color == 0

    model_cache = _model_dir(node_local_cache, model)

    if my_rank == 0:
        regular_files = []
        symlinks = []
        for dirpath, _, filenames in os.walk(model_cache):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.islink(filepath):
                    symlinks.append((filepath, os.readlink(filepath)))
                else:
                    regular_files.append(filepath)
        ###
        if cache_modelinfo:
            for dirpath, _, filenames in os.walk(node_local_vllm_cache):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.islink(filepath):
                        symlinks.append((filepath, os.readlink(filepath)))
                    else:
                        regular_files.append(filepath)

        if not regular_files and not symlinks:
            print(
                f"WARNING: No files found in {model_cache}. Nothing to sync.",
                file=sys.stderr,
            )
    else:
        regular_files = None
        symlinks = None

    regular_files = comm.bcast(regular_files, root=0)
    symlinks = comm.bcast(symlinks, root=0)

    if not regular_files and not symlinks:
        sub_comm.Free()
        return

    recv_buffer = bytearray(chunk_size)

    for file in regular_files:
        if is_node_lead and sub_rank > 0:
            os.makedirs(os.path.dirname(file), exist_ok=True)

        if sub_rank == 0:
            file_size = os.path.getsize(file)
        else:
            file_size = None
        file_size = sub_comm.bcast(file_size, root=0)

        if file_size == 0:
            if is_node_lead and sub_rank > 0:
                open(file, "wb").close()
            if ppn > 1:
                comm.Barrier()
            continue

        base_part_size = file_size // ppn
        remainder = file_size % ppn
        if my_color < remainder:
            my_part_size = base_part_size + 1
            part_start = my_color * (base_part_size + 1)
        else:
            my_part_size = base_part_size
            part_start = remainder * (base_part_size + 1) + (my_color - remainder) * base_part_size

        if ppn > 1 and my_part_size > 0:
            part_file = f"{file}.__part{my_color}__"
        else:
            part_file = file

        nchunks = math.ceil(my_part_size / chunk_size) if my_part_size > 0 else 0

        if my_part_size > 0:
            if sub_rank == 0:
                f_in = open(file, "rb")
                f_in.seek(part_start)
            else:
                f_in = None

            if sub_rank > 0:
                os.makedirs(os.path.dirname(part_file), exist_ok=True)
                f_out = open(part_file, "wb")
            else:
                f_out = None

            try:
                for cid in range(nchunks):
                    current_chunk_size = min(chunk_size, my_part_size - cid * chunk_size)
                    if sub_rank == 0:
                        chunk = f_in.read(current_chunk_size)
                        recv_buffer[:current_chunk_size] = chunk
                    sub_comm.Bcast([recv_buffer, current_chunk_size, MPI.BYTE], root=0)
                    if sub_rank > 0:
                        f_out.write(recv_buffer[:current_chunk_size])
            finally:
                if f_in is not None:
                    f_in.close()
                if f_out is not None:
                    f_out.close()

        if ppn > 1:
            comm.Barrier()
            if is_node_lead and sub_rank > 0:
                with open(file, "wb") as f_merged:
                    for p in range(ppn):
                        pf = f"{file}.__part{p}__"
                        if os.path.exists(pf):
                            with open(pf, "rb") as pf_in:
                                while True:
                                    data = pf_in.read(chunk_size)
                                    if not data:
                                        break
                                    f_merged.write(data)
                            os.remove(pf)

    if is_node_lead and sub_rank > 0:
        for link_path, target in symlinks:
            os.makedirs(os.path.dirname(link_path), exist_ok=True)
            if os.path.lexists(link_path):
                os.remove(link_path)
            os.symlink(target, link_path)

    sub_comm.Free()

    if my_rank == 0:
        print(
            f"Successfully scattered {len(regular_files)} files and "
            f"{len(symlinks)} symlinks to {comm.size // ppn - 1} worker nodes."
        )


def distribute_model(
    model: str,
    cache_dir: str,
    nnodes: int,
    node_local_cache: str = "/tmp/model_cache",
    sync_np: int = 16,
    scatter_ppn: int = 1,
    chunk_size: int = 100 * 1024 * 1024,
    logger: Logger = None,
    cpu_binding: Optional[str] = None,
    cache_modelinfo: bool = False,
    vllm_cache: Optional[str] = None,
    node_local_vllm_cache: Optional[str] = None,
    tool: SyncTool = "rsync",
):
    sync_to_root(
        model=model,
        cache_dir=cache_dir,
        node_local_cache=node_local_cache,
        np=sync_np,
        tool=tool,
        logger=logger,
        cache_modelinfo=cache_modelinfo,
        vllm_cache=vllm_cache,
        node_local_vllm_cache=node_local_vllm_cache,
    )
    if logger:
        logger.info("Done sync to root")
    scatter_from_root(
        model=model,
        node_local_cache=node_local_cache,
        nnodes=nnodes,
        ppn=scatter_ppn,
        chunk_size=chunk_size,
        logger=logger,
        cpu_binding=cpu_binding,
        cache_modelinfo=cache_modelinfo,
        node_local_vllm_cache=node_local_vllm_cache,
    )
    if logger:
        logger.info("Done scatter from root")


def sync_to_root(
    model: str,
    cache_dir: str,
    node_local_cache: str = "/tmp/model_cache",
    np: int = 16,
    logger: Logger = None,
    cache_modelinfo: bool = False,
    vllm_cache: Optional[str] = None,
    node_local_vllm_cache: Optional[str] = None,
    tool: SyncTool = "rsync",
) -> list:
    """Copy the model from ``cache_dir`` (shared filesystem) to ``node_local_cache`` on this
    node, with ``rsync -a`` (default; files already there are skipped) or ``dsync`` (MPI, ``np``
    ranks; needs mpiFileUtils). Raises RuntimeError if a copy fails."""
    _check_sync_tool(tool)
    processes = []

    def _sync(src, dst):
        if not os.path.isdir(src):
            raise RuntimeError(f"nothing to copy: {src} is not a directory")
        os.makedirs(dst, exist_ok=True)
        if tool == "rsync":
            cmd = ["rsync", "-a", f"{src}/", f"{dst}/"]
        else:
            cmd = ["mpirun", "-np", str(np), "-ppn", str(np), "dsync", f"{src}/", f"{dst}/"]
        if logger:
            logger.info(f"Copying {src} -> {dst}: {' '.join(cmd)}")
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(
                f"{tool} {src} -> {dst} failed (rc={p.returncode})\n"
                f"stdout: {_tail(p.stdout)}\nstderr: {_tail(p.stderr)}"
            )
        return p

    processes.append(_sync(_model_dir(cache_dir, model), _model_dir(node_local_cache, model)))

    if cache_modelinfo:
        if vllm_cache is None or node_local_vllm_cache is None:
            if logger:
                logger.error("Need vllm_cache and node_local_vllm_cache directories")
            raise ValueError("Need vllm_cache and node_local_vllm_cache directories")

        if logger:
            logger.info("Copying model infos, torch aot compile")

        for dirname in ["modelinfos", "torch_aot_compile", "torch_compile_cache"]:
            if os.path.exists(os.path.join(vllm_cache, dirname)):
                if logger:
                    logger.info(f"Copying {dirname}")
                src = os.path.join(vllm_cache, dirname)
                dst = os.path.join(node_local_vllm_cache, dirname)
                processes.append(_sync(src, dst))

    return processes


def scatter_from_root(
    model: str,
    node_local_cache: str,
    nnodes: int,
    ppn: int = 1,
    chunk_size: int = 100 * 1024 * 1024,
    logger: Logger = None,
    cpu_binding: Optional[str] = None,
    cache_modelinfo: bool = False,
    node_local_vllm_cache: Optional[str] = None,
):
    if cache_modelinfo and node_local_vllm_cache is None:
        if logger:
            logger.error("nodel_local_vllm_cache is needed")
        raise ValueError("nodel_local_vllm_cache is needed")
    cmd = ["mpirun", "-np", str(nnodes * ppn), "-ppn", str(ppn)]
    if cpu_binding:
        cmd += [f"{cpu_binding}"]

    cmd += [sys.executable, "-c"]
    if cache_modelinfo:
        cmd += [
            f"from ensemble_launcher.inference.copy_model import _scatter_fn; "
            f"_scatter_fn({node_local_cache!r}, {model!r}, {chunk_size!r}, {ppn!r}, {cache_modelinfo!r}, {node_local_vllm_cache!r})",
        ]
    else:
        cmd += [
            f"from ensemble_launcher.inference.copy_model import _scatter_fn; "
            f"_scatter_fn({node_local_cache!r}, {model!r}, {chunk_size!r}, {ppn!r})",
        ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if logger:
        logger.info(f"Scatter_from_root: Executing {cmd}")

    if p.returncode != 0:
        raise RuntimeError(
            f"scatter failed (rc={p.returncode})\nstdout: {p.stdout}\nstderr: {p.stderr}"
        )
    elif logger:
        logger.debug(p.stdout)

    return p


def _scatter_command(
    model: str,
    node_local_cache: str,
    hosts: List[str],
    ppn: int,
    chunk_size: int,
    mpi_config: Optional["MPIConfig"],
) -> List[str]:
    """The MPI command running `_scatter_fn` with ``ppn`` ranks on each of ``hosts`` in order,
    so rank 0 (the reader) is on ``hosts[0]``."""
    if mpi_config is None:
        from ensemble_launcher.config import MPIConfig

        mpi_config = MPIConfig()
    cfg = mpi_config
    if cfg.hosts_flag is None:
        raise ValueError(f"{cfg.launcher} takes no host list (hosts_flag is None)")
    cmd = [cfg.launcher, cfg.nprocesses_flag, str(len(hosts) * ppn)]
    if cfg.processes_per_node_flag:
        cmd += [cfg.processes_per_node_flag, str(ppn)]
    cmd += [cfg.hosts_flag, ",".join(hosts)]
    cmd += [
        sys.executable,
        "-c",
        "from ensemble_launcher.inference.copy_model import _scatter_fn; "
        f"_scatter_fn({node_local_cache!r}, {model!r}, {chunk_size!r}, {ppn!r})",
    ]
    return cmd


async def ascatter_to_hosts(
    model: str,
    node_local_cache: str,
    source_host: str,
    hosts: List[str],
    *,
    mpi_config: Optional["MPIConfig"] = None,
    ppn: int = 1,
    chunk_size: int = 100 * 1024 * 1024,
    logger: Optional[Logger] = None,
) -> None:
    """Copy ``{node_local_cache}/hub/models--{model}`` from ``source_host``'s local disk to the
    same path on each of ``hosts``, in one MPI job (rank 0 on ``source_host`` reads; one rank
    group per other host writes). Async, so the caller's loop keeps running; cancelling it
    kills the job. Raises RuntimeError if the job fails."""
    targets = [h for h in dict.fromkeys(hosts) if h != source_host]
    if not targets:
        return
    cmd = _scatter_command(
        model, node_local_cache, [source_host, *targets], ppn, chunk_size, mpi_config
    )
    if logger:
        logger.info(f"Scattering {model} from {source_host} to {targets}: {' '.join(cmd)}")
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await proc.communicate()
    finally:
        if proc.returncode is None:  # cancelled: don't leave the job running
            proc.kill()
            await proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(
            f"scatter to {targets} failed (rc={proc.returncode})\n"
            f"stdout: {_tail(stdout.decode(errors='replace'))}\n"
            f"stderr: {_tail(stderr.decode(errors='replace'))}"
        )
    if logger:
        logger.debug(stdout.decode(errors="replace"))
