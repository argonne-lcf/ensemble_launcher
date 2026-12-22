import functools
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import cloudpickle

logger = logging.getLogger(__name__)


_ENV_NAME_INVALID = re.compile(r"[^A-Za-z0-9_]")


def _env_safe_hostname(hostname: str) -> str:
    """Replace every character outside ``[A-Za-z0-9_]`` with ``_`` so a hostname can
    be the suffix of a shell identifier (e.g. ``AVAILABLE_GPUS_<host>``). HPC
    hostnames like Polaris (``x3001c0s13b0n0.hsn.cm.polaris.alcf.anl.gov``) or
    Aurora (``aurora-node-01``) otherwise contain ``.``/``-`` that ``export`` and
    parameter expansion reject. The bash consumer in ``gen_affinity_bash_script_2``
    applies the identical normalization ``${h//[!a-zA-Z0-9_]/_}``; the
    ``AVAILABLE_GPUS_`` prefix already starts with a letter, so a leading-digit
    host still yields a valid shell identifier.
    """
    return _ENV_NAME_INVALID.sub("_", hostname)


def _call_cloudpickled(blob: bytes, *args, **kwargs):
    return cloudpickle.loads(blob)(*args, **kwargs)


def for_process_pool(fn: Callable, by_value: bool) -> Callable:
    """``fn`` as a stdlib process pool should send it. The pool pickles with plain pickle,
    which sends a function by name. A task with ``serialize_executable_by_value`` (the
    `Task` default; the worker passes it as the executor's ``by_value``) came by value and
    must go on by value -- a Parsl app, a decorated function, a closure or a client's
    ``__main__`` function can't be found by name -- so it goes as cloudpickle bytes.
    Otherwise (``el submit --call``, the master launching child nodes) it goes by name."""
    if not by_value:
        return fn
    return functools.partial(_call_cloudpickled, cloudpickle.dumps(fn))


def run_callable_with_affinity(
    fn: Callable,
    args: Tuple = (),
    kwargs: Optional[Dict] = None,
    cpu_id: Optional[List[int]] = None,
    env: Optional[Dict[str, Any]] = None,
):
    """
    Function to run a callable on specific cpus and reset affinity after execution.
    """
    import os

    if env is None:
        env = {}
    if kwargs is None:
        kwargs = {}
    original_affinity = None
    if cpu_id is not None and len(cpu_id) > 0:
        try:
            original_affinity = os.sched_getaffinity(0)
            os.sched_setaffinity(0, cpu_id)
        except Exception:
            pass
            # print(f"Setting affinity failed with exception {e}")

    original_env = os.environ.copy()
    os.environ.update(env)

    try:
        result = fn(*args, **kwargs)
    finally:
        os.environ.clear()
        os.environ.update(original_env)
        # Reset affinity
        if cpu_id is not None and original_affinity is not None:
            try:
                os.sched_setaffinity(0, original_affinity)
            except Exception:
                pass
                # print(f"Resetting affinity failed with exception {e}")
    return result


def run_cmd(
    cmd: str,
    args: Tuple = (),
    kwargs: Optional[Dict] = None,
    cpu_id: Optional[List[int]] = None,
    env: Optional[Dict[str, Any]] = None,
    return_stdout: bool = False,
    run_dir: Optional[str] = None,
    stdout_file: Optional[str] = None,
    stderr_file: Optional[str] = None,
):
    """Run a command task (split on whitespace, no shell) and return its stdout when
    ``return_stdout``, else None. Runs in ``run_dir``; ``stdout_file`` / ``stderr_file``
    (relative to ``run_dir``) take the output. A non-zero exit raises ``RuntimeError`` with
    the return code, as `AsyncMPIExecutor` does."""
    import os
    import subprocess

    if env is None:
        env = {}
    if kwargs is None:
        kwargs = {}
    argv = [s.strip() for s in cmd.split()]

    original_affinity = None
    if cpu_id is not None and len(cpu_id) > 0:
        try:
            original_affinity = os.sched_getaffinity(0)
            os.sched_setaffinity(0, cpu_id)
        except Exception:
            pass
    merged_env = os.environ.copy()
    merged_env.update(env)
    kwargs_list = []
    for k, v in kwargs.items():
        kwargs_list.extend([str(k), str(v)])

    base_dir = run_dir or os.getcwd()

    def _open(name: Optional[str]):
        if not name:
            return None, None
        path = os.path.join(base_dir, name)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return open(path, "w"), path

    out_fh, out_path = _open(stdout_file)
    err_fh, err_path = _open(stderr_file)
    try:
        result = subprocess.run(
            argv + list(args) + kwargs_list,
            stdout=out_fh if out_fh else (subprocess.PIPE if return_stdout else None),
            stderr=err_fh if err_fh else (subprocess.PIPE if return_stdout else None),
            text=True,
            env=merged_env,
            cwd=run_dir,
        )
    finally:
        for fh in (out_fh, err_fh):
            if fh is not None:
                fh.close()
        if cpu_id is not None and original_affinity is not None:
            try:
                os.sched_setaffinity(0, original_affinity)
            except Exception:
                pass

    def _read(path: Optional[str], captured: Optional[str]) -> str:
        if path is not None:
            with open(path, "r", errors="replace") as f:
                return f.read()
        return captured or ""

    if result.returncode != 0:
        err = _read(err_path, result.stderr)[-2048:].strip()
        raise RuntimeError(
            f"Command failed with return code {result.returncode}: {cmd}"
            + (f"\n{err}" if err else "")
        )
    if return_stdout:
        return _read(out_path, result.stdout)
    return None


"""
this function generates a bash script that can be used to set the affinity mask for the GPUs
when all ranks on various nodes use the same GPU
"""


def gen_affinity_bash_script_1(num_gpus: int, num_ranks: int, gpu_selector: str) -> str:
    """
    ``num_gpus / num_ranks`` is the (possibly fractional) number of GPUs each
    rank should get. Expressed as the rational ``num_gpus/num_ranks`` rather
    than a pre-divided float so the slice math below stays in bash integer
    arithmetic: ``start_idx`` is the floor of ``rank * num_gpus / num_ranks``,
    and the slice length is ``num_gpus // num_ranks`` when that is at least
    1 (multiple whole GPUs per rank), or 1 when ranks share a single GPU
    (``num_gpus < num_ranks``, e.g. 1 GPU shared by 4 ranks all resolve to
    the same index).
    """
    bash_script = [
        "#!/bin/bash",
        "##get the free gpus from the environment variable",
        r'IFS="," read -ra my_free_gpus <<< "$AVAILABLE_GPUS"',
        "# Get the RankID from different launcher",
        "if [[ -v MPI_LOCALRANKID ]]; then",
        "   _MPI_RANKID=$MPI_LOCALRANKID ",
        "elif [[ -v PALS_LOCAL_RANKID ]]; then",
        "   _MPI_RANKID=$PALS_LOCAL_RANKID",
        "fi",
        "unset EnableWalkerPartition",
        "export ZE_FLAT_DEVICE_HIERARCHY=FLAT" if gpu_selector == "ZE_AFFINITY_MASK" else "",
        "export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1" if gpu_selector == "ZE_AFFINITY_MASK" else "",
        "# Calculate the GPUs assigned to this rank",
        f"start_idx=$(( (_MPI_RANKID * {num_gpus}) / {num_ranks} ))",
        f"num_gpus_per_rank=$(( {num_gpus} / {num_ranks} ))",
        'if [ "$num_gpus_per_rank" -lt 1 ]; then num_gpus_per_rank=1; fi',
        "rank_gpus=$(IFS=','; echo \"${my_free_gpus[@]:${start_idx}:${num_gpus_per_rank}}\")",
        f"export {gpu_selector}" + r"=${rank_gpus}",
        '"$@"',
    ]
    return "\n".join(bash_script)


"""
this function generates a bash script that can be used to set the affinity mask for the GPUs
when all ranks on various nodes use different GPUs
"""


def gen_affinity_bash_script_2(num_gpus: int, num_ranks: int, gpu_selector: str) -> str:
    """
    the below bash script is adapted from gpu_tile_compact.sh script from aurora

    See ``gen_affinity_bash_script_1`` for the ``num_gpus/num_ranks`` slicing
    rationale; this variant differs only in reading a per-hostname GPU list.
    """
    bash_script = [
        "#!/bin/bash",
        "##get the hostname",
        "hname=$(hostname)",
        "##sanitize to a valid shell identifier (mirrors _env_safe_hostname)",
        r'safe_hname="${hname//[!a-zA-Z0-9_]/_}"',
        "##get the free gpus from the environment variable",
        r'var="AVAILABLE_GPUS_${safe_hname}"',
        r'IFS="," read -ra my_free_gpus <<< "${!var}"',
        "# Get the RankID from different launcher",
        "if [[ -v MPI_LOCALRANKID ]]; then",
        "   _MPI_RANKID=$MPI_LOCALRANKID ",
        "elif [[ -v PALS_LOCAL_RANKID ]]; then",
        "   _MPI_RANKID=$PALS_LOCAL_RANKID",
        "fi",
        "unset EnableWalkerPartition",
        "export ZE_FLAT_DEVICE_HIERARCHY=FLAT" if gpu_selector == "ZE_AFFINITY_MASK" else "",
        "export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1" if gpu_selector == "ZE_AFFINITY_MASK" else "",
        "# Calculate the GPUs assigned to this rank",
        f"start_idx=$(( (_MPI_RANKID * {num_gpus}) / {num_ranks} ))",
        f"num_gpus_per_rank=$(( {num_gpus} / {num_ranks} ))",
        'if [ "$num_gpus_per_rank" -lt 1 ]; then num_gpus_per_rank=1; fi',
        "rank_gpus=$(IFS=','; echo \"${my_free_gpus[@]:${start_idx}:${num_gpus_per_rank}}\")",
        f"export {gpu_selector}" + r"=${rank_gpus}",
        '"$@"',
    ]
    return "\n".join(bash_script)


class ExecutorRegistry:
    def __init__(self):
        self._available_executors: Dict = {}
        self._async_executors: List = []

    def register(self, name: str, type: str = "async"):
        def decorator(cls: Type[Any]):
            self._available_executors[name] = cls
            if type == "async":
                self._async_executors.append(name)
            return cls

        return decorator

    @property
    def available_executors(self) -> List[str]:
        return list(self._available_executors.keys())

    @property
    def async_executors(self) -> List[str]:
        return self._async_executors

    def create_executor(self, name: str, args: Tuple = (), kwargs: Optional[Dict] = None):
        if kwargs is None:
            kwargs = {}
        try:
            return self._available_executors[name](*args, **kwargs)
        except KeyError:
            logger.error(
                f"Executor '{name}' not found in registry. Available {self._available_executors.keys()}"
            )
            raise


executor_registry = ExecutorRegistry()
