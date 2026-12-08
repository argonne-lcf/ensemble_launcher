"""The master's child processes: launch them, see them come up, see them die.

A `ChildManager` owns the child executor. It is handed child `Node` objects on ``launch_q``
(a batch of one or many; a relaunch is just another batch) and reports on ``events``: a
child is up (heartbeat synced and its `NodeUpdate` delivered) or dead (declared dead by the
HB process). It never touches the scheduler or the master's state: what to do about a dead
child -- give up, or relaunch it with a fresh object -- is the master's decision.
"""

import asyncio
import concurrent.futures
import json
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Dict, NamedTuple, Optional

from ensemble_launcher.comm import AsyncComm
from ensemble_launcher.comm.messages import NodeUpdate
from ensemble_launcher.config import LauncherConfig
from ensemble_launcher.executors import Executor, executor_registry
from ensemble_launcher.scheduler.resource import (
    JobResource,
    NodeResourceCount,
    NodeResourceList,
)

from .node import Node
from .utils import async_load_str_file


class ChildEvent(NamedTuple):
    """What the manager reports about one child process."""

    child_id: str
    alive: bool  # True: up (synced, NodeUpdate delivered); False: dead
    error: Optional[str] = None  # why it died (the process's exception), if known


@dataclass
class _Proc:
    """One child process."""

    obj: Node
    future: Any = None  # executor future (one mpiexec of several children: shared)
    task: Optional[asyncio.Task] = None  # its _up task


class ChildManager:
    """Launches the child objects put on ``launch_q``; reports each one up or dead on
    ``events``.

    Args:
        node_id: the master's id.
        head_node: the master's own head node (children on it get an mpiexec of their own).
        config: the master's config.
        comm: the master's comm: pipes, heartbeat sync, dead events, `NodeUpdate`.
        nodes: the master's nodes (the executor's ``max_workers`` is its first node's cpus).
        logger: the master's logger.
    """

    def __init__(
        self,
        node_id: str,
        head_node: Optional[str],
        config: LauncherConfig,
        comm: AsyncComm,
        nodes: JobResource,
        logger: logging.Logger,
    ):
        self.node_id = node_id
        self._head_node = head_node
        self._config = config
        self._comm = comm
        self.logger = logger
        self.launch_q: asyncio.Queue = asyncio.Queue()  # Dict[str, Node] batches
        self.events: asyncio.Queue = asyncio.Queue()  # ChildEvent
        self._procs: Dict[str, _Proc] = {}
        self._loop_task: Optional[asyncio.Task] = None

        name = config.child_executor_name
        assert name in executor_registry.async_executors, (
            f"Executor {name} not found in async executors {executor_registry.async_executors}"
        )
        kwargs = {
            "logger": logger.getChild("executor"),
            "max_workers": nodes.resources[0].cpu_count,
        }
        if name == "async_mpi":
            kwargs["mpi_config"] = config.mpi_config
        # The child executor launches nodes rather than tasks, but it is built from the same
        # registry, so it takes its configuration from the same place.
        self.executor: Executor = executor_registry.create_executor(
            name, kwargs=config.executor_kwargs(name, **kwargs)
        )
        self.logger.info(f"Created {name} executor")

    def start(self) -> None:
        """Start taking batches off ``launch_q``."""
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._loop())

    async def close(self) -> None:
        """Stop reporting, shut the executor down (SIGTERM the children, each closes itself;
        kill what is left after ``child_stop_timeout``), then cancel what still runs."""
        tasks = [t for t in (self._loop_task, *(p.task for p in self._procs.values())) if t]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.logger.info("Shutting down executor")
        timeout = self._config.child_stop_timeout
        if hasattr(self.executor, "ashutdown"):
            await self.executor.ashutdown(timeout=timeout)
        else:
            await asyncio.to_thread(self.executor.shutdown, timeout=timeout)
        self.logger.info("Done Shutting down executor")
        for p in self._procs.values():
            if p.future is not None and not p.future.done():
                p.future.cancel()
        self._procs.clear()

    async def _loop(self) -> None:
        while True:
            batch: Dict[str, Node] = await self.launch_q.get()
            for child_id, obj in batch.items():
                self._procs[child_id] = _Proc(obj)
            try:
                for child_id, obj in batch.items():
                    info = obj.info()
                    obj.parent_data_conn, obj.parent_hb_conn = await self._comm.create_child_pipe(
                        child_id=info.node_id, child_secret_id=info.secret_id
                    )
                await self._launch_children(batch)
            except Exception as e:
                # Not raised: a child that never pings is declared dead by the HB process
                # (startup deadline), and reported like any other death.
                self.logger.error(f"{self.node_id}: Launching {list(batch)} failed: {e}")
            for child_id in batch:
                self._procs[child_id].task = asyncio.create_task(self._up(child_id))

    async def _launch_children(self, batch: Dict[str, Node]) -> None:
        """Launch one child or many. Without mpiexec, each child is submitted on its own.
        With it, the batch is split into groups and each group is one mpiexec, one rank per
        child: a child on this master's own head node alone; the others together if
        ``sequential_child_launch`` is False, or None and their head resources are equal;
        else one by one. Every rank reads the same file and takes its own child."""
        env = os.environ.copy()
        if self._config.child_executor_name != "async_mpi":
            for child_id, obj in batch.items():
                req = JobResource(
                    resources=[NodeResourceList(cpus=obj.init_nodes.resources[0].cpus)],
                    nodes=obj.init_nodes.nodes[:1],
                )
                self._procs[child_id].future = self.executor.submit(
                    req, obj.create_an_event_loop, env=env
                )
            return

        own = [c for c, obj in batch.items() if obj.init_nodes.nodes[0] == self._head_node]
        rest = [c for c in batch if c not in own]
        heads_equal = all(
            batch[c].init_nodes.resources[0] == batch[rest[0]].init_nodes.resources[0] for c in rest
        )
        seq = self._config.sequential_child_launch
        together = len(rest) > 1 and (seq is False or (seq is None and heads_equal))
        groups = [[c] for c in own] + ([rest] if together else [[c] for c in rest])

        # CPU binding, for an mpiexec of several children with equal head resources only.
        bind, cfg = {}, self._config.mpi_config
        if together and heads_equal and cfg.cpu_bind_method != "none" and cfg.cpu_bind_flag:
            if cfg.cpu_bind_method == "bind-to":  # OpenMPI: --bind-to core --map-by <map_by>
                bind = {cfg.cpu_bind_flag: "core", "--map-by": cfg.openmpi_map_by}
            elif cfg.cpu_bind_method == "list":
                head = batch[rest[0]].init_nodes.resources[0]
                cpus = sorted(
                    head.cpus if isinstance(head, NodeResourceList) else range(head.cpu_count)
                )
                bind = {cfg.cpu_bind_flag: f"list:{cpus[0]}-{cpus[-1]}"}
            else:
                self.logger.warning(
                    f"Unknown cpu_bind_method '{cfg.cpu_bind_method}'. Not setting child affinity."
                )

        async def mpiexec(group) -> None:
            heads = [batch[c].init_nodes.nodes[0] for c in group]
            by_host: Dict[str, list] = {}
            for c, head in zip(group, heads):
                by_host.setdefault(head, []).append(batch[c].asdict())
            fname = os.path.join(self.executor.tmp_dir, f"children_{uuid.uuid4()}.json")
            # Writes once if tmp_dir is shared, else to each head node's /tmp.
            if not await self.executor.write_file_to_nodes(
                fname, json.dumps(by_host, default=str), heads
            ):
                raise RuntimeError(f"Copying {fname} to {heads} failed")
            mpi_kwargs = bind if len(group) > 1 else {}
            self.logger.info(f"Launching {group} in one mpiexec, mpi_kwargs={mpi_kwargs}")
            req = JobResource(resources=[NodeResourceCount(ncpus=1)] * len(group), nodes=heads)
            script = async_load_str_file.replace("json_file_path", f"'{fname}'")
            future = self.executor.submit(
                req, ["python", "-c", script], env=env, mpi_kwargs=mpi_kwargs
            )
            for c in group:
                self._procs[c].future = future

        await asyncio.gather(*(mpiexec(g) for g in groups))

    async def _up(self, child_id: str) -> None:
        """One child process: wait for its first heartbeat, deliver its `NodeUpdate`, report
        it up; then wait for the HB process to declare it dead and report that. Both sync
        steps also end on the dead event, so a child that never comes up is reported dead
        (the HB process's startup deadline)."""
        proc = self._procs[child_id]
        dead = self._comm.child_dead_event(child_id)
        if dead is None:
            self.logger.error(f"{self.node_id}: {child_id} is unknown to the comm")
            self._report_dead(child_id, proc, "unknown to the comm")
            return
        up = await self._comm.sync_heartbeat_with_child(child_id=child_id)
        if up:
            self.logger.info(f"Successfully synced heart beat with {child_id}")
            update = NodeUpdate(nodes=proc.obj.init_nodes)
            # A child must have its nodes before its tasks. It pings, so keep trying until
            # the update is delivered or the child dies; wait an ACK timeout between tries
            # (an unreachable peer fails at once).
            while not await self._comm.send_message_to_child(
                child_id, update, retries=self._config.send_retries
            ):
                if dead.is_set():
                    up = False
                    break
                self.logger.warning(
                    f"{self.node_id}: NodeUpdate to {child_id} not delivered yet; retrying"
                )
                try:
                    await asyncio.wait_for(dead.wait(), timeout=self._config.send_timeout)
                except asyncio.TimeoutError:
                    pass
        if up:
            self.logger.info(
                f"{self.node_id}: Sent node update to {child_id} containing "
                f"{len(update.nodes.nodes)} nodes"
            )
            self.events.put_nowait(ChildEvent(child_id, True))
            await dead.wait()
        self.logger.warning(f"{self.node_id}: Child {child_id} declared dead by HB process")
        self._report_dead(child_id, proc)

    def _report_dead(self, child_id: str, proc: _Proc, error: Optional[str] = None) -> None:
        """Stop the process (if it still runs), forget it, and report it dead with its
        exception."""
        fut = proc.future
        if fut is not None:
            if not fut.done():
                fut.cancel()
            if fut.done():
                try:
                    exc = fut.exception()
                    if exc is not None:
                        error = str(exc)
                        self.logger.error(f"Child {child_id} failed with exception: {exc}")
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    pass
        if self._procs.get(child_id) is proc:
            del self._procs[child_id]
        self.events.put_nowait(ChildEvent(child_id, False, error))
