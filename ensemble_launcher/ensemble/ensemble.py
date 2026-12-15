from __future__ import annotations

import ast
import enum
import hashlib
import os
import pickle
import struct
import warnings
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    TypedDict,
    Union,
)

import cloudpickle
import numpy as np
from pydantic import AfterValidator, BaseModel, Field, StringConstraints, ValidationInfo

if TYPE_CHECKING:
    from ensemble_launcher.scheduler.resource import JobResource


class TaskStatus(enum.Enum):
    NOT_READY = "not_ready"
    READY = "ready"
    RUNNING = "running"
    FAILED = "failed"
    SUCCESS = "success"


UID_BYTES = 16
STR_BYTES = 32


def _truncate(v: str, info: ValidationInfo) -> str:
    if len(v) > STR_BYTES:
        warnings.warn(f"{info.field_name} is longer than {STR_BYTES} characters; truncated")
        return v[:STR_BYTES]
    return v


STR_FMT = Annotated[
    str, StringConstraints(min_length=1, ascii_only=True), AfterValidator(_truncate)
]

_DEEP_FIELDS = (
    "executable",
    "args",
    "kwargs",
    "env",
    "exception",
    "cpu_affinity",
    "gpu_affinity",
    "run_dir",
    "stdout_file",
    "stderr_file",
    "status",
    "result",
    "exception",
    "start_time",
    "end_time",
    "driver_only",
)

_DEEP_FIELDS_NO_EXEC = (
    "args",
    "kwargs",
    "env",
    "exception",
    "cpu_affinity",
    "gpu_affinity",
    "run_dir",
    "stdout_file",
    "stderr_file",
    "status",
    "result",
    "exception",
    "start_time",
    "end_time",
    "driver_only",
)


class Task(BaseModel):
    task_id: STR_FMT
    nnodes: int
    ppn: int
    executable: Union[str, Callable] = None
    ngpus_per_process: Union[int, float] = 0
    args: Tuple = Field(default_factory=tuple)
    kwargs: Dict = Field(default_factory=dict)
    env: Dict = Field(default_factory=dict)
    status: TaskStatus = TaskStatus.NOT_READY
    estimated_runtime: float = 0.0
    exception: Optional[str] = None
    result: Optional[Any] = None
    cpu_affinity: List[int] = Field(default_factory=list)
    gpu_affinity: List[Union[int, str]] = Field(default_factory=list)
    run_dir: Optional[Union[str, os.PathLike]] = None
    start_time: Any = None
    end_time: Any = None
    executor_name: Optional[STR_FMT] = None
    tag: Optional[STR_FMT] = None
    stdout_file: Optional[str] = None
    stderr_file: Optional[str] = None
    serialize_executable_by_value: bool = True
    driver_only: bool = False
    """Reserve nnodes but run a single driver process on one node.
    The driver launches across the reservation itself (e.g. an ASE calculator
    that shells out to mpiexec). The full reservation — node list and per-node
    CPU/GPU ids — is exported to the driver through the environment."""

    uid: bytes = Field(default_factory=lambda: os.urandom(UID_BYTES))
    """Internal 16-byte id EL routes and stores the task by. Set when the Task is created;
    ``task_id`` stays the user's name for it and need not be unique."""

    def get_resource_requirements(self) -> "JobResource":
        """Build JobResource requirements from this Task."""
        return resource_requirements(
            self.nnodes, self.ppn, self.ngpus_per_process, self.cpu_affinity, self.gpu_affinity
        )


def resource_requirements(
    nnodes: int,
    ppn: int,
    ngpus_per_process: Union[int, float],
    cpu_affinity: Optional[List[int]] = None,
    gpu_affinity: Optional[List[Union[int, str]]] = None,
) -> "JobResource":
    """The JobResource a task with these fields needs. Shared by `Task` and `TaskMeta`."""
    from ensemble_launcher.scheduler.resource import (
        JobResource,
        NodeResourceCount,
        NodeResourceList,
    )

    req = JobResource(
        resources=[
            NodeResourceCount(ncpus=ppn, ngpus=ngpus_per_process * ppn) for i in range(nnodes)
        ]
    )
    cpu_affinity = cpu_affinity or []
    gpu_affinity = gpu_affinity or []
    if len(cpu_affinity) > 0 or len(gpu_affinity) > 0:
        ncpus = ppn * nnodes
        ngpus = ncpus * ngpus_per_process
        if ncpus >= 1 and ngpus > 0:
            if cpu_affinity and (ngpus_per_process > 0 and not gpu_affinity):
                # Ignore cpu_affinity if gpu_affinity is not set
                return req

            if gpu_affinity and not cpu_affinity:
                # Ignore gpu_affinity if cpu_affinity is not set
                return req

            # Distribute the (possibly fractional) total GPU demand evenly
            # across the explicitly requested ids, so a fractional
            # ngpus_per_process still works with gpu_affinity set.
            gpu_amount_per_id = ngpus / len(gpu_affinity)
            req = JobResource(
                resources=[
                    NodeResourceList.request(
                        cpus=tuple(cpu_affinity),
                        gpus=gpu_affinity,
                        gpu_fraction=gpu_amount_per_id,
                    )
                    for node in range(nnodes)
                ]
            )
        elif ncpus >= 1 and ngpus == 0:
            if len(cpu_affinity) == ppn:
                req = JobResource(
                    resources=[NodeResourceList(cpus=tuple(cpu_affinity)) for node in range(nnodes)]
                )
            else:
                # This is a multi threading case where we might need more physical core per process
                pass
        else:
            pass

    return req


# --------------------------------------------------------------------------- #
#  Per-task encoding, used by TaskUpdate (comm/messages.py)                    #
# --------------------------------------------------------------------------- #

# Every field except the deep ones and uid, in a fixed order. A task's metadata record is one
# ``META_DTYPE`` row; policies read whole columns, or one row at a time through TaskMeta.
META_FIELDS: Tuple[str, ...] = tuple(
    f for f in Task.model_fields if f not in _DEEP_FIELDS and f != "uid"
)

_META_DTYPE = {
    "nnodes": "<i4",  # 4 bytes, little-endian int32
    "ppn": "<i4",  # 4 bytes
    "ngpus_per_process": "<f8",  # 8 bytes, float64 (int or float today)
    "estimated_runtime": "<f8",  # 8 bytes
    "serialize_executable_by_value": "?",  # 1 byte, bool
    "task_id": f"S{STR_BYTES}",  # 32 bytes, null-padded ASCII
    "executor_name": f"S{STR_BYTES}",  # 32 bytes, empty means None
    "tag": f"S{STR_BYTES}",  # 32 bytes, empty means None
}
assert set(_META_DTYPE.keys()) == set(META_FIELDS), "All meta fields need a dtype"

META_DTYPE = np.dtype([(d, _META_DTYPE[d]) for d in META_FIELDS])  # 153 bytes per task

_OPTIONAL_STR = ("executor_name", "tag")
_STR_INDEX = tuple(i for i, f in enumerate(META_FIELDS) if META_DTYPE[f].kind == "S")
_OPTIONAL_INDEX = frozenset(META_FIELDS.index(f) for f in _OPTIONAL_STR)
_NGPUS_INDEX = META_FIELDS.index("ngpus_per_process")


def encode_meta_array(tasks: Sequence[Task]) -> np.ndarray:
    """The tasks' metadata records as one ``META_DTYPE`` array, row i = tasks[i]."""
    arr = np.empty(len(tasks), dtype=META_DTYPE)
    tdict = [t.__dict__ for t in tasks]
    for name in META_DTYPE.names:
        col = [t[name] for t in tdict]
        if name in _OPTIONAL_STR:
            col = [v or "" for v in col]  # None -> "", decoded back to None
        arr[name] = col
    return arr


def decode_meta_array(buf, offset: int = 0, count: int = -1) -> np.ndarray:
    """A ``META_DTYPE`` view of ``buf`` (no copy)."""
    return np.frombuffer(buf, dtype=META_DTYPE, count=count, offset=offset)


def meta_row_values(arr: np.ndarray, row: int) -> tuple:
    """One record as Python values in ``META_FIELDS`` order: str (``None`` for an empty
    optional string), int, float, bool -- never numpy scalars or bytes."""
    values = list(arr[row].item())
    for i in _STR_INDEX:
        s = values[i].decode("ascii")
        values[i] = None if (not s and i in _OPTIONAL_INDEX) else s
    g = values[_NGPUS_INDEX]
    if g.is_integer():
        values[_NGPUS_INDEX] = int(g)
    return tuple(values)


def encode_deep(task: Task) -> bytes:
    """A task's deep record (executable, args, kwargs, env, result), as `Task.pack` used to."""
    d = task.__dict__
    if task.serialize_executable_by_value:
        return cloudpickle.dumps({f: d[f] for f in _DEEP_FIELDS})
    exec_blob = pickle.dumps(d["executable"])
    rest_blob = cloudpickle.dumps({f: d[f] for f in _DEEP_FIELDS_NO_EXEC})
    return struct.pack("!I", len(exec_blob)) + exec_blob + rest_blob


def decode_deep(buf, by_value: bool) -> Dict[str, Any]:
    if by_value:
        return cloudpickle.loads(buf)
    (exec_len,) = struct.unpack_from("!I", buf, 0)
    executable = pickle.loads(buf[4 : 4 + exec_len])
    deep = cloudpickle.loads(buf[4 + exec_len :])
    deep["executable"] = executable
    return deep


def build_task(uid: bytes, meta_values: tuple, deep: Dict[str, Any]) -> Task:
    """A full Task from its decoded records, skipping validation (it was validated when created)."""
    fields = dict(zip(META_FIELDS, meta_values))
    fields.update(deep)
    fields["uid"] = uid
    return Task.model_construct(**fields)


_BY_VALUE_INDEX = META_FIELDS.index("serialize_executable_by_value")

# Names the layout of a task's wire record; changes whenever META_DTYPE does. Stored next to a
# task kept outside a message (the mailbox), so a reader with another layout refuses it.
TASK_FORMAT = "v1:" + hashlib.sha1(str(META_DTYPE.descr).encode()).hexdigest()[:12]


def encode_task(task: Task) -> Tuple[bytes, bytes]:
    """One task's wire record, as a `TaskUpdate` row holds it: ``(meta, deep)`` -- one
    ``META_DTYPE`` record and the deep blob. The uid is not part of it."""
    return encode_meta_array([task]).tobytes(), encode_deep(task)


def decode_task(uid: bytes, meta: bytes, deep: bytes) -> Task:
    """The Task of an `encode_task` record, with ``uid`` (what `TaskUpdate.task` does)."""
    values = meta_row_values(decode_meta_array(meta), 0)
    return build_task(uid, values, decode_deep(deep, values[_BY_VALUE_INDEX]))


class TaskMeta:
    """Read-only view of one task's non-deep fields, decoded from its metadata record.

    Built on demand (``store[uid]``) and meant to be dropped right after use: holding many of
    these alive would bring back the per-task objects the blob format exists to avoid.
    """

    __slots__ = ("uid", "_values")

    def __init__(self, uid: bytes, values: tuple):
        self.uid = uid
        self._values = values  # in META_FIELDS order; each field is a property below

    def get_resource_requirements(self) -> "JobResource":
        return resource_requirements(self.nnodes, self.ppn, self.ngpus_per_process)

    def __repr__(self) -> str:
        return f"TaskMeta(uid={self.uid.hex()}, task_id={self.task_id!r}, nnodes={self.nnodes}, ppn={self.ppn})"


def _meta_property(i: int, name: str) -> property:
    return property(lambda self: self._values[i], doc=f"Task.{name}")


for _i, _name in enumerate(META_FIELDS):
    setattr(TaskMeta, _name, _meta_property(_i, _name))
del _i, _name


_TASK_REQUIRED = {"task_id", "nnodes", "ppn", "executable"}
TaskKwargs = TypedDict(
    "TaskKwargs",
    {k: v.annotation for k, v in Task.model_fields.items() if k not in _TASK_REQUIRED},
    total=False,
)


class _AsyncWrapper:
    """Picklable sync wrapper around an ``async def`` callable.

    A nested closure (e.g. defined inside ``model_post_init``) cannot be
    pickled by the standard ``pickle`` module used by ``ProcessPoolExecutor``.
    A top-level class instance is picklable as long as the wrapped function is
    also picklable (i.e. defined at module level).
    """

    __slots__ = ("_fn", "_loop")

    def __init__(self, fn: Callable, loop: Optional[Any] = None) -> None:
        self._fn = fn
        self._loop = loop

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._loop is not None:
            return self._loop.run_until_complete(self._fn(*args, **kwargs))
        from ensemble_launcher.loop import run

        return run(self._fn(*args, **kwargs))


class AsyncTask(Task):
    """A Task whose executable is an ``async def`` callable.

    After initialisation ``executable`` is transparently replaced with a sync
    wrapper so the task works with ``AsyncProcessPoolExecutor`` without any
    changes to the worker.

    If ``loop`` is set the wrapper calls ``loop.run_until_complete``; otherwise
    it uses ``asyncio.run``.

    Usage::

        async def my_sim(x: float) -> float:
            await asyncio.sleep(0)
            return x ** 2

        task = AsyncTask(task_id="t0", nnodes=1, ppn=1,
                         executable=my_sim, args=(3.0,))

        el = EnsembleLauncher(ensemble_file={"t0": task}, ...)
    """

    loop: Optional[Any] = None

    def model_post_init(self, _: Any) -> None:
        object.__setattr__(self, "executable", _AsyncWrapper(self.executable, self.loop))


def _parse_linspace(value: str) -> list:
    """``linspace(start, stop, num)`` -> its values, as ``np.linspace`` gives them. The text
    comes from ensemble files and the command line, so it is parsed (numbers only), never
    evaluated."""
    text = value[len("linspace") :].strip()
    try:
        args = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        raise ValueError(f"bad linspace {value!r}: expected linspace(start, stop, num)") from None
    if (
        not isinstance(args, tuple)
        or len(args) != 3
        or not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in args)
        or not float(args[2]).is_integer()
    ):
        raise ValueError(f"bad linspace {value!r}: expected linspace(start, stop, num)")
    return np.linspace(args[0], args[1], int(args[2])).tolist()


def fill_template(text: str, row: dict, options: Sequence[str]) -> str:
    """Replace ``{opt}`` in ``text`` by ``row[opt]`` for each option; other braces are left
    alone (plain replacement, not ``str.format``)."""
    for opt in options:
        text = text.replace(f"{{{opt}}}", str(row[opt]))
    return text


def check_ensemble_info(ensemble_info: dict) -> None:
    for key in ("nnodes", "relation", "cmd_template"):
        if key not in ensemble_info:
            raise ValueError(f"ensemble needs {key!r}")


def expand_ensemble(ensemble_name: str, ensemble_info: dict) -> Tuple[List[dict], List[str]]:
    """Expand one ensemble into one dict per task: list-valued fields are combined by
    ``relation`` (``one-to-one``: zipped, all lists the same length; ``many-to-many``: every
    combination, the first list varying slowest), ``"linspace(a, b, n)"`` strings become
    lists, and scalar fields are copied into every row. Each row also gets ``ensemble_name``,
    ``index`` and the defaults of `TaskFactory._set_defaults` (``id``, ``run_dir``, ``ppn``,
    ``env``). Returns the rows and the names of the list-valued fields."""
    check_ensemble_info(ensemble_info)
    ensemble = dict(ensemble_info)
    relation = ensemble["relation"]
    for key, value in ensemble.items():
        if isinstance(value, str) and value.startswith("linspace"):
            ensemble[key] = _parse_linspace(value)

    list_options = [k for k, v in ensemble.items() if isinstance(v, list)]
    scalars = [k for k in ensemble if k not in list_options]

    if relation == "one-to-one":
        lengths = {len(ensemble[k]) for k in list_options}
        if len(lengths) > 1:
            raise ValueError(
                "one-to-one needs lists of one length; got "
                + ", ".join(f"{k}: {len(ensemble[k])}" for k in list_options)
            )
        ntasks = lengths.pop() if lengths else 1
        picks = [[i] * len(list_options) for i in range(ntasks)]
    elif relation == "many-to-many":
        dims = [len(ensemble[k]) for k in list_options]
        ntasks = int(np.prod(dims)) if dims else 1
        picks = [list(np.unravel_index(i, dims)) for i in range(ntasks)] if dims else [[]]
    else:
        raise ValueError(f"unknown relation {relation!r} (one-to-one or many-to-many)")

    rows = []
    cwd = os.getcwd()  # once: a getcwd per row was a third of `el submit-batch`'s time
    for i, pick in enumerate(picks):
        row = {"ensemble_name": ensemble_name, "index": i}
        for k in scalars:
            row[k] = ensemble[k]
        for k, j in zip(list_options, pick):
            row[k] = ensemble[k][int(j)]
        rows.append(TaskFactory._set_defaults(row, tuple(list_options), cwd))
    return rows, list_options


class TaskFactory:
    """A stateless generator of tasks from the ensemble json file"""

    @staticmethod
    def get_tasks(ensemble_name: str, ensemble_info: dict) -> Dict[str, Task]:
        """Return dictionary of Task objects"""
        tasks, list_options = TaskFactory._generate_ensemble(ensemble_name, ensemble_info)
        task_objects = {}
        for task_id, task_dict in tasks.items():
            # Replace placeholders in cmd_template with actual task values
            cmd = fill_template(task_dict["cmd_template"], task_dict, list_options)

            task_objects[task_id] = Task(
                task_id=task_dict["id"],
                nnodes=task_dict["nnodes"],
                ppn=task_dict["ppn"],
                ngpus_per_process=task_dict.get("ngpus_per_process", 0),
                executable=cmd,
                env=task_dict.get("env", {}),
                run_dir=task_dict["run_dir"],
                cpu_affinity=[int(i) for i in task_dict["cpu_affinity"].split(",")]
                if "cpu_affinity" in task_dict
                else [],
                gpu_affinity=task_dict["gpu_affinity"].split(",")
                if "gpu_affinity" in task_dict
                else [],
                stdout_file=task_dict.get("stdout_file", None),
                stderr_file=task_dict.get("stderr_file", None),
            )
        return task_objects

    @staticmethod
    def check_ensemble_info(ensemble_info: dict):
        check_ensemble_info(ensemble_info)

    @staticmethod
    def _generate_ensemble(ensemble_name: str, ensemble_info: dict) -> tuple:
        rows, list_options = expand_ensemble(ensemble_name, ensemble_info)
        return {row["id"]: row for row in rows}, list_options

    @staticmethod
    def _generate_task_id(task: dict, list_options: tuple) -> str:
        bin_options_str = "-".join(f"{k}-{task[k]}" for k in list_options)
        unique_str = f"{task['ensemble_name']}-{task['index']}-{bin_options_str}"
        return unique_str

    @staticmethod
    def _set_defaults(task: dict, list_options: tuple, cwd: Optional[str] = None) -> dict:
        task["id"] = TaskFactory._generate_task_id(task, list_options)

        cwd = cwd or os.getcwd()
        if "run_dir" not in task.keys():
            task["run_dir"] = cwd
        else:
            task["run_dir"] = os.path.join(cwd, task["run_dir"])

        if "ppn" not in task.keys():
            task["ppn"] = 1

        if "env" not in task.keys():
            task["env"] = {}

        return task
