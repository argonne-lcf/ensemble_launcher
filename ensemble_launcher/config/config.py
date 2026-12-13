import logging
import multiprocessing as mp
import os
import secrets
from collections import Counter
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    field_validator,
    model_validator,
)

from .executor_config import ExecutorConfig, coerce_executor_config
from .mpi_config import MPIConfig


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    nlevels: int = 1
    nchildren: int = 1
    leaf_nodes: int = 1
    strict_priority: bool = False  # If True, tasks are scheduled in strict priority order (no lower-priority task runs before a higher-priority one)
    initial_state: Dict[str, Any] = Field(default_factory=dict)
    """Seeds ``policy.state``, the mutable key-value state exposed by ``PolicyStateMixin``.

    Unlike the fields above -- which configure the policy once, at construction -- this is
    read by the policy on every decision and can be rewritten at runtime from outside the
    orchestrator via ``PolicyClient``. Put anything a controller or autotuner might want to
    adjust mid-run here (weights, thresholds, pinning hints).
    """


def _reject_duplicates(field_name: str, ids: list) -> list:
    dupes = sorted({str(i) for i, n in Counter(ids).items() if n > 1}, key=str)
    if dupes:
        raise ValueError(
            f"SystemConfig.{field_name} contains duplicate ids: {dupes}. "
            "Repeating an id to oversubscribe a device is no longer supported here; "
            "express sharing per-task instead, e.g. Task(ngpus_per_process=0.25) "
            "to let 4 tasks share one GPU."
        )
    return ids


class SystemConfig(BaseModel):
    """Input configuration of the system"""

    name: str
    ncpus: int = mp.cpu_count()
    ngpus: int = 0
    cpus: List[int] = Field(default_factory=list)
    gpus: List[Union[str, int]] = Field(default_factory=list)

    @field_validator("cpus")
    @classmethod
    def _no_duplicate_cpus(cls, v: List[int]) -> List[int]:
        return _reject_duplicates("cpus", v)

    @field_validator("gpus")
    @classmethod
    def _no_duplicate_gpus(cls, v: List[Union[str, int]]) -> List[Union[str, int]]:
        return _reject_duplicates("gpus", v)


def get_system_config(name="aurora"):
    if name == "aurora":
        return SystemConfig(
            name="aurora",
            ncpus=102,
            ngpus=12,
            cpus=list(range(1, 52)) + list(range(53, 104)),
            gpus=list(map(str, range(12))),
        )
    elif name == "polaris":
        return SystemConfig(
            name="polaris",
            ncpus=32,
            ngpus=4,
            cpus=list(range(32)),
            gpus=list(range(4)),
        )
    else:
        raise NotImplementedError(f"unknown system {name}")


aurora_config = get_system_config("aurora")
polaris_config = get_system_config("polaris")


class MailboxConfig(BaseModel):
    """A persistent mailbox in front of the cluster (``ideas/04-mailbox.md``): ``el submit`` /
    ``el run`` put tasks in it, and bridges started by ``el start`` run them."""

    backend: Literal["redis"] = "redis"
    # redis://[:password@]host:6379/0 -- one Redis (or Redis database) per mailbox. None: the
    # mailbox `el mailbox start` runs (from `dir`), started by `el start` if it isn't running.
    url: Optional[str] = None
    dir: str = os.path.join(".el", "mailbox")  # data dir of the server `el start` uses / starts
    result_ttl: float = 7 * 86400  # seconds a finished task's record and result are kept
    max_inflight: int = 10000  # per bridge: tasks submitted and not yet finished
    max_attempts: int = 3  # submits per task before it is "lost"
    heartbeat_s: float = 10.0  # bridge liveness beat
    dead_after_s: float = 30.0  # a bridge silent this long is dead; its tasks are rerun
    bridge_node_ids: List[str] = Field(default_factory=lambda: ["global"])  # one bridge each
    batch: int = 1000  # per bridge: most tasks taken from the mailbox per loop
    # The bridge's ClusterClient. 0: each batch the bridge takes is sent at once (lowest
    # latency); > 0: tasks are buffered and sent every this many seconds or when
    # task_buffer_size are waiting (fewer, larger TaskUpdates; higher throughput).
    task_flush_interval: float = 0.0
    task_buffer_size: int = 10000


class LauncherConfig(BaseModel):
    """Configuration for launcher"""

    child_executor_name: str = "async_processpool"
    task_executor_name: Union[str, List[str]] = "async_processpool"
    comm_name: Literal["async_zmq"] = "async_zmq"
    report_interval: float = 10.0
    return_stdout: bool = False
    worker_logs: bool = False
    master_logs: bool = False
    sequential_child_launch: Optional[bool] = (
        None  ##If True, launch children one by one even for MPI executor
    )
    gpu_selector: str = "ZE_AFFINITY_MASK"
    log_dir: str = "logs"  # Directory for log files
    log_level: int = logging.INFO
    children_scheduler_policy: str = (
        "simple_split_children_policy"  ##Policy to use for children scheduler
    )
    task_scheduler_policy: str = (
        "fifo_policy"  ##Policy to use for the worker's task scheduler (unscored deque)
    )
    policy_config: PolicyConfig = Field(default_factory=PolicyConfig)
    enable_workstealing: bool = (
        False  ##If True, master will listen for task requests from worker children
    )
    cluster: bool = False  # Eager result delivery + submit() API
    enable_policy_client: bool = False
    """Serve each node's scheduling-policy state over a ZMQ endpoint for ``PolicyClient``.

    Gated separately from ``cluster`` because tuning a policy is useful in a plain blocking
    ``run()`` too. Requires ``checkpoint_dir`` -- clients discover the endpoint from disk.
    Implied by ``cluster=True``.
    """
    checkpoint_dir: Optional[str] = None  # Directory for checkpoints; None disables checkpointing
    checkpoint_interval: Optional[float] = (
        None  # Seconds between checkpoints; None follows report_interval
    )
    heartbeat_interval: float = 1.0  # heart beat interval

    heartbeat_dead_threshold: float = 30.0  # Seconds before HB process declares a peer dead.

    req_res: bool = True  # Enable ACK-based guaranteed delivery
    send_retries: int = 10  # Retries on ACK timeout for one-shot control messages (Stop, NodeUpdate, Done); req_res=True only
    # Max sends in flight per peer, for every Sender: TaskUpdates to each child, result batches
    # to each destination (masters and workers). A send takes everything queued, so while one
    # waits for its ACK the next one grows: 1 sends fewer, bigger messages. A failed send is
    # resent in its slot; with more than 1, newer sends can overtake a resend.
    max_inflight_sends: int = 1
    assign_chunk_size: int = (
        4096  # Masters place tasks this many at a time, yielding to the event loop between chunks
    )
    comm_io_process: bool = False  # Data connections (req_res) run their socket, ACKs and sends in a process of their own, so a busy event loop can't delay ACKs
    send_timeout: float = 1.0  # Per-attempt ACK timeout in seconds (req_res=True only)

    overload_orchestrator_core: bool = True  # Setting this to false reserves the first core of the head compute node for EL orchestrator

    restart_children_on_failure: bool = True
    child_restart_retries: int = 3  # Relaunches of a dead child (in a row, before it reaches RUNNING again) before giving up on it

    child_startup_timeout: float = (
        120.0  # Seconds a launched child has to send its first heartbeat before it is declared dead
    )
    child_stop_timeout: float = 30.0  # Seconds a stopping master gives its child processes to exit after SIGTERM before killing them

    # Head-node health check (opt in). When a child dies, its master checks the child's
    # head node with one command (ssh by default):
    # imports, a TCP connect back to this master, and free memory. A node that fails or
    # does not answer within node_check_timeout is taken out of service for good.
    # Off by default because the default command needs passwordless ssh between compute
    # nodes, which not every site allows. Where ssh fails, every node looks bad (each dead
    # child loses its head node, then is given up on), so turn this on only if it works,
    # or set node_check_cmd.
    node_health_check: bool = False
    node_check_timeout: float = 15.0  # Seconds per node for the whole check (connect included)
    node_check_cmd: Optional[List[str]] = (
        None  # Template with {host}, {timeout}, {python}, {script}; None: ssh
    )
    node_check_max_concurrent: int = 32  # Nodes checked at once
    node_check_slow_import: float = 10.0  # Imports slower than this mark the node slow (bad)
    node_check_min_mem_frac: float = (
        0.1  # Fail the node if less than this fraction of memory is available
    )

    result_buffer_size: int = (
        1000000  # No longer read: workers batch results by result_flush_interval only
    )

    result_flush_interval: float = 5.0  # Workers only: a result sender waits this long after taking a result, then sends everything queued. Masters forward results as they arrive

    task_buffer_size: int = 1000000  # no longer read by masters (one TaskUpdate per child per incoming update); kept so configs load

    cluster_secret: Optional[str] = None

    task_flush_interval: float = 5.0  # no longer read by masters (tasks are sent as soon as they are placed); kept so configs load

    task_request_size: Optional[int] = None  # size of the task request in work stealing mode

    task_request_interval: float = (
        0.5  # Seconds between periodic task requests in workstealing mode
    )

    # Where each node (master or worker) keeps its tasks; see ensemble_launcher/taskstore.
    task_store: str = "segment"  # registered TaskStore implementation
    task_store_hot_bytes: int = 1 << 30  # task bytes kept in memory per node; the rest goes to disk
    task_store_dir: Optional[str] = None  # where offloaded tasks go; None = node-local $TMPDIR

    mpi_config: MPIConfig = MPIConfig(
        flavor="mpich"
    )  ## Configuration to help build mpi options like -np, -ppn etc

    mailbox: Optional[MailboxConfig] = None
    """Serve a persistent mailbox (``el submit`` / ``el run``): ``el start`` starts one bridge
    per ``mailbox.bridge_node_ids``. Requires ``cluster`` and ``checkpoint_dir``."""

    executor_configs: Dict[str, SerializeAsAny[ExecutorConfig]] = Field(default_factory=dict)
    """Per-executor constructor arguments, keyed by the executor's registered name.

    The arguments an executor is built with are otherwise either derived at runtime by the
    orchestrator node constructing it (its logger, its node's core count) or taken from the
    top-level scalars above, which every executor shares.  An entry here overrides both, so
    one executor can be configured without disturbing the others -- ``{"async_pinned":
    {"gpus": [0, 1, 2, 3]}}``.

    ``SerializeAsAny`` is required: annotated as the base class alone, pydantic would serialize
    to :class:`ExecutorConfig` and silently drop every subclass field on the way to a worker.
    """

    @model_validator(mode="after")
    def _check_mailbox(self):
        if self.mailbox is not None and not (self.cluster and self.checkpoint_dir):
            raise ValueError("mailbox requires cluster=True and a checkpoint_dir")
        return self

    @field_validator("executor_configs", mode="before")
    @classmethod
    def _coerce_executor_configs(cls, value):
        """Build each entry as the subclass registered for its key.

        The dict key is the discriminator -- an executor name already identifies its
        configuration class -- so the entries need no tag field of their own.
        """
        if not isinstance(value, dict):
            return value
        return {name: coerce_executor_config(name, entry) for name, entry in value.items()}

    def executor_kwargs(self, name: str, **runtime: Any) -> Dict[str, Any]:
        """Constructor arguments for one executor.

        Args:
            name: The executor's registered name, e.g. ``"async_loky"``
            runtime: Arguments derived by the caller -- the logger, the node's core count,
                anything else that cannot be written into a config ahead of time
        Returns:
            ``runtime``, with this executor's configured fields merged over it.  With no
            entry for ``name`` this is ``runtime`` unchanged, so a config that sets no
            ``executor_configs`` behaves exactly as before.
        """
        kwargs = dict(runtime)
        config = self.executor_configs.get(name)
        if config is not None:
            kwargs.update(config.overrides())
        return kwargs

    def model_post_init(self, _) -> None:
        if self.cluster and self.cluster_secret is None:
            object.__setattr__(self, "cluster_secret", secrets.token_hex(16))

    def __str__(self) -> str:
        """Return a nicely formatted string representation of the config"""
        lines = [f"{self.__class__.__name__}:"]
        for field_name, field_value in self.__dict__.items():
            lines.append(f"  {field_name}: {field_value}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return a detailed string representation"""
        return self.__str__()
