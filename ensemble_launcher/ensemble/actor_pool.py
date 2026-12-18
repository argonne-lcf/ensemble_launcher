import asyncio
import contextlib
import enum
import math
import secrets
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type, Union

from ensemble_launcher.comm.pipe import ClientConnection, ServerConnection, transport_registry
from ensemble_launcher.ensemble.actor import (
    Actor,
    ActorCallError,
    ActorHandle,
    ActorLost,
    action,
)


@dataclass
class AutoscaleConfig:
    """Sizing of an `ActorPool`, within ``[min_actors, max_actors]``.

    ``mode="load"``: the pool wants ``ceil(calls / max_inflight_per_actor)`` actors (calls
    through the pool, running or waiting). It launches up to that at once, and retires an
    actor that has had no call for ``idle_timeout`` seconds while it has more than it wants.

    It checks every ``scale_interval``, and a failed launch holds further launches back for
    ``launch_retry_delay``.

    ``mode="manual"``: for actors whose work bypasses the pool (e.g. servers that clients
    reach directly; `OnlineVLLMPool` routes HTTP through the pool instead). No scaling loop: the pool starts with
    ``min_actors`` and changes size only by `ActorPool.add_actors` / `remove_actors`. A lost
    actor is dropped, not replaced.
    """

    mode: str = "load"
    min_actors: int = 1
    max_actors: int = 1
    max_inflight_per_actor: int = 1
    idle_timeout: float = 60.0
    scale_interval: float = 0.5
    launch_retry_delay: float = 5.0

    def __post_init__(self):
        if not 0 <= self.min_actors <= self.max_actors or self.max_actors < 1:
            raise ValueError(f"need 0 <= min_actors <= max_actors, max >= 1: {self}")
        if self.max_inflight_per_actor < 1:
            raise ValueError("max_inflight_per_actor must be >= 1")
        if self.mode not in ("load", "manual"):
            raise ValueError(f"mode must be 'load' or 'manual', not {self.mode!r}")


class MemberState(enum.Enum):
    STARTING = "starting"  # submitted, not ready yet
    READY = "ready"  # takes calls
    RETIRING = "retiring"  # being stopped, takes no new calls


@dataclass
class Member:
    """One child actor of a pool."""

    name: str
    launch_number: int  # the pool's launch counter when it was launched (name suffix)
    actor_id: str
    state: MemberState = MemberState.STARTING
    inflight: int = 0
    idle_since: float = 0.0
    watcher: Optional[asyncio.Task] = field(default=None, repr=False)


class ActorPool(Actor):
    """An Actor that runs a pool of child Actors as cluster tasks.

    The pool answers on its own connection (either kind, like any actor) and reaches its
    children through an `ActorHandle` on a server connection of its own: each child dials it
    (fan-out).

    A handle made with ``ActorPool.create_handle(conn, actor_class=...)`` has the wrapped
    actor's actions: each call goes to a child with a free slot. The pool starts with
    ``autoscale.min_actors`` children and sizes itself as `AutoscaleConfig` says (default:
    one child; a fixed size n is ``min_actors=max_actors=n``). A child is lost when its
    handle says so (no heartbeat, or not ready within ``child_ready_timeout``); in load
    mode the scaler replaces it.
    """

    def __init__(
        self,
        name: str,
        conn: Union[ServerConnection, ClientConnection],
        actor_class: Type[Actor],
        actor_kwargs: Dict[str, Any],
        task_kwargs: Dict[str, Any],
        checkpoint_dir: str,
        checkpoint_timeout: float = 300,
        child_transport: str = "zmq",
        req_res: bool = False,
        child_send_timeout: float = 5.0,
        child_send_retries: int = 3,
        submit_to: str = "global",
        child_ready_timeout: float = 600.0,
        autoscale: Optional[AutoscaleConfig] = None,
        heartbeat_interval: Optional[float] = 1.0,
        heartbeat_timeout: float = 10.0,
        child_orphan_timeout: Optional[float] = 30.0,
        child_stop_timeout: float = 30.0,
        **kwargs,
    ):
        super().__init__(
            name,
            conn,
            heartbeat_interval=heartbeat_interval,
            heartbeat_timeout=heartbeat_timeout,
            **kwargs,
        )
        self._actor_class = actor_class
        self._checkpoint_dir = checkpoint_dir
        self._checkpoint_timeout = checkpoint_timeout
        self._submit_to = submit_to
        self._child_transport_name = child_transport
        self._req_res = req_res
        self._child_send_timeout = child_send_timeout
        self._child_send_retries = child_send_retries
        self._child_ready_timeout = child_ready_timeout
        self._child_orphan_timeout = child_orphan_timeout
        self._child_stop_timeout = child_stop_timeout

        self._autoscale = autoscale or AutoscaleConfig()

        # Every child is built from the same kwargs.
        self._actor_kwargs = dict(actor_kwargs)
        self._task_kwargs = dict(task_kwargs)

        self._child_handle: Optional[ActorHandle] = None
        self._server_conn: Optional[ServerConnection] = None
        self._transport = None
        self._server_id: Optional[str] = None
        self._server_secret: Optional[str] = None
        self._cluster_client = None
        self._members: Dict[str, Member] = {}  # launch order
        self._lost: Dict[str, str] = {}  # actors dropped since the start (not retired): why
        self._launch_counter = 0  # child names: {pool}-child-{counter}, never reused
        # A semaphore whose permits name a child: one entry per free call slot. A child that
        # leaves just stops putting its name back; entries it left behind are skipped.
        self._free_slots_by_child: Optional[asyncio.Queue] = None
        self._calls = 0  # forwarded calls running or waiting: the load
        self._wake_scaler: Optional[asyncio.Event] = None
        self._scaler_task: Optional[asyncio.Task] = None
        self._last_launch_failure = -math.inf
        self._background: set = set()

    # ------------------------------------------------------------------ #
    #  Handle                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def create_handle(
        cls,
        conn: Union[ServerConnection, ClientConnection],
        actor_class: Optional[Type[Actor]] = None,
        **kwargs,
    ) -> ActorHandle:
        """A handle on the pool. With ``actor_class`` it also has that actor's actions
        (the pool's own win on a name clash, e.g. ``stop``)."""
        sigs = actor_class._build_action_signatures() if actor_class is not None else {}
        sigs.update(cls._build_action_signatures())
        return ActorHandle(conn, sigs, **kwargs)

    # ------------------------------------------------------------------ #
    #  Start                                                               #
    # ------------------------------------------------------------------ #

    async def on_start(self):
        self._free_slots_by_child = asyncio.Queue()
        self._wake_scaler = asyncio.Event()
        try:
            self._transport = transport_registry.get(self._child_transport_name)["transport"]()
            self._server_id = f"{self._name}_pool"
            self._server_secret = secrets.token_hex(16)
            self._server_conn = self._transport.get_server_connection(
                self._server_id, self._server_secret, req_res=self._req_res, address=None
            )
            from ensemble_launcher.orchestrator import ClusterClient  # noqa: E402

            self._cluster_client = ClusterClient(
                node_id=self._submit_to,
                checkpoint_dir=self._checkpoint_dir,
                checkpoint_timeout=self._checkpoint_timeout,
            )
            await asyncio.to_thread(self._cluster_client.start)

            self._child_handle = ActorHandle(
                self._server_conn,
                self._actor_class._build_action_signatures(),
                send_timeout=self._child_send_timeout,
                send_retries=self._child_send_retries,
                heartbeat_interval=self._heartbeat_interval,
                heartbeat_timeout=self._heartbeat_timeout,
                ready_timeout=self._child_ready_timeout,
            )
            await self._child_handle.open()

            for _ in range(self._autoscale.min_actors):
                self._launch_member()
            self.logger.info(f"submitted {self._autoscale.min_actors} children")

            await self._child_handle.wait_for_ready(
                expected=self._autoscale.min_actors, timeout=self._child_ready_timeout
            )
            self.logger.info(f"ActorPool '{self._name}': {len(self._ready())} children ready")
            if self._autoscale.mode == "load":
                self._scaler_task = asyncio.create_task(self._scale_loop())
        except Exception as e:
            if self._child_handle is not None:
                await self._child_handle.close()
            self.logger.error(f"on_start failed with Exception {e!r}")
            raise

    # ------------------------------------------------------------------ #
    #  Members                                                             #
    # ------------------------------------------------------------------ #

    def _ready(self) -> List[Member]:
        return [m for m in self._members.values() if m.state is MemberState.READY]

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _launch_member(self) -> Member:
        """Build one child, submit it as a cluster task, and watch it."""
        k = self._launch_counter
        self._launch_counter += 1
        akw = dict(self._actor_kwargs)
        tkw = dict(self._task_kwargs)

        for key in ("name", "conn"):
            if akw.pop(key, None) is not None:
                self.logger.warning(f"actor_kwargs {key!r} is ignored: the pool sets it")
        name = f"{self._name}-child-{k}"

        _, client = self._transport.create_child_pipe(
            self._server_id,
            self._server_secret,
            name,
            self._server_secret,
            req_res=self._req_res,
        )
        child = self._actor_class(name=name, conn=client, **akw)
        child.orphan_timeout = self._child_orphan_timeout

        task_id = tkw.pop("task_id", name)
        task = child.create_task(
            task_id=task_id, nnodes=tkw.pop("nnodes"), ppn=tkw.pop("ppn"), **tkw
        )
        self._cluster_client.submit(task)

        member = Member(name=name, launch_number=k, actor_id=f"{name}:{self._server_secret}")
        self._members[name] = member
        member.watcher = self._spawn(self._watch_member(member))
        self.logger.info(f"launched {name}")
        return member

    async def _watch_member(self, m: Member):
        """An actor's whole life: STARTING -> READY on its ready signal, then removed when
        the handle declares it lost -- the one way any actor leaves the pool: it confirmed
        `stop` (retired), stopped answering heartbeats, or was not ready within
        ``child_ready_timeout`` (the handle's ``ready_timeout``)."""
        try:
            await self._child_handle.wait_actor_ready(m.actor_id)
        except ActorLost:
            pass  # never became ready: `lost` below returns at once
        else:
            if m.state is MemberState.STARTING:
                await self._setup_member(m)
        reason = await self._child_handle.lost(m.actor_id)
        if m.state is MemberState.RETIRING:  # we stopped it: not a loss
            self.logger.info(f"{m.name} retired")
            self._remove_member(m)
            return
        if m.state is MemberState.STARTING:  # a failed launch: hold the next ones back
            self._last_launch_failure = asyncio.get_running_loop().time()
        self.logger.warning(f"{m.name} lost: {reason}")
        self._lost[m.name] = reason
        self._remove_member(m)

    async def _setup_member(self, m: Member) -> None:
        """A child sent its ready signal: run `_on_member_ready`, then give it its call
        slots. A child whose setup fails is retired and never takes a call."""
        try:
            await self._on_member_ready(m)
        except Exception as e:
            if m.state is not MemberState.STARTING:  # retired or removed meanwhile
                self.logger.info(f"{m.name}: setup ended ({e!r}); it is leaving the pool")
                return
            self.logger.error(f"{m.name}: setup after ready failed: {e!r}; retiring it")
            self._last_launch_failure = asyncio.get_running_loop().time()
            m.state = MemberState.RETIRING
            self._spawn(self._retire_member(m))
            return
        if m.state is not MemberState.STARTING:  # retired or removed meanwhile
            return
        m.state = MemberState.READY
        m.idle_since = asyncio.get_running_loop().time()
        self.logger.info(f"{m.name} ready")
        for _ in range(self._autoscale.max_inflight_per_actor):
            self._free_slots_by_child.put_nowait(m.name)

    async def _on_member_ready(self, m: Member) -> None:
        """Hook: a child is up, before it gets call slots (e.g. learn its address).
        Raising retires it."""

    def _on_member_removed(self, m: Member) -> None:
        """Hook: a child left the pool (retired or lost)."""

    def _remove_member(self, m: Member) -> None:
        if self._members.pop(m.name, None) is None:
            return
        self._on_member_removed(m)
        if m.watcher is not None and m.watcher is not asyncio.current_task():
            m.watcher.cancel()
        self._child_handle.forget(m.actor_id)
        self._server_conn.remove_expected_remote(m.name)
        self._wake_scaler_loop()

    async def _retire_member(self, m: Member):
        """Mark it retiring and send it `stop`. Its confirmation makes the handle declare it
        lost, and `_watch_member` removes it (so does a missed heartbeat, if it never
        confirms). A child still starting is stopped once it is up."""
        m.state = MemberState.RETIRING  # (callers may have set it already)
        self.logger.info(f"retiring {m.name}")
        try:
            await self._child_handle.call_action("stop", actor_id=m.actor_id)
        except Exception as e:
            self.logger.warning(f"stopping {m.name} failed: {e!r}")

    # ------------------------------------------------------------------ #
    #  Dispatch                                                            #
    # ------------------------------------------------------------------ #

    def _is_ready(self, name: str) -> bool:
        m = self._members.get(name)
        return m is not None and m.state is MemberState.READY

    async def _acquire_slot(self) -> Member:
        """Take a free call slot; the child it belongs to."""
        while True:
            if self._free_slots_by_child.empty():
                self._wake_scaler_loop()  # no slot free: the scaler may launch
            name = await self._free_slots_by_child.get()
            if self._is_ready(name):  # else its child left: skip the stale slot
                return self._members[name]

    @contextlib.asynccontextmanager
    async def _use_slot(self):
        """Hold one free call slot for the block; yields its child. Counted as load
        (``_calls``) while waiting and running, and in the child's ``inflight`` while
        running (a busy child is never retired). The slot goes back when the block ends,
        if the child is still ready."""
        self._calls += 1
        try:
            m = await self._acquire_slot()
            m.inflight += 1
            try:
                yield m
            finally:
                m.inflight -= 1
                if m.inflight == 0:
                    m.idle_since = asyncio.get_running_loop().time()
                if self._is_ready(m.name):
                    self._free_slots_by_child.put_nowait(m.name)
        finally:
            self._calls -= 1

    async def _invoke(self, peer: str, req_id: str, msg):
        """Actions the pool has run here; the wrapped actor's go to a child (outside the
        pool's own worker slots: forwarding only awaits)."""
        action_name, args, kwargs = msg
        if (
            action_name in type(self).__actions__
            or action_name not in self._actor_class.__actions__
        ):
            return await super()._invoke(peer, req_id, msg)
        try:
            async with self._use_slot() as m:
                result = await self._child_handle.call_action(
                    action_name, args or (), kwargs, actor_id=m.actor_id
                )
        except ActorCallError as e:
            self._reply(peer, action_name, e.info, req_id, False)
            return
        self._reply(peer, action_name, result, req_id, True)

    # ------------------------------------------------------------------ #
    #  Scaling                                                             #
    # ------------------------------------------------------------------ #

    def _wake_scaler_loop(self) -> None:
        """Run a scaling check now instead of at the next ``scale_interval`` (load mode;
        manual mode has no loop)."""
        if self._scaler_task is not None:
            self._wake_scaler.set()

    async def _scale_loop(self):
        while True:
            try:
                await asyncio.wait_for(
                    self._wake_scaler.wait(), timeout=self._autoscale.scale_interval
                )
            except asyncio.TimeoutError:
                pass
            self._wake_scaler.clear()
            try:
                self._scale_once()
            except Exception as e:
                self.logger.error(f"scaling failed: {e!r}")

    def _scale_once(self) -> None:
        """One scaling check (load mode): launch up to what the load needs, or retire idle
        extras."""
        cfg = self._autoscale
        now = asyncio.get_running_loop().time()
        ready = self._ready()
        starting = [m for m in self._members.values() if m.state is MemberState.STARTING]
        want = math.ceil(self._calls / cfg.max_inflight_per_actor)
        want = min(max(want, cfg.min_actors), cfg.max_actors)
        active = len(ready) + len(starting)

        if want > active:
            if now - self._last_launch_failure >= cfg.launch_retry_delay:
                for _ in range(want - active):
                    self._launch_member()
        elif active > want:
            idle = sorted(
                (m for m in ready if m.inflight == 0 and now - m.idle_since >= cfg.idle_timeout),
                key=lambda m: m.idle_since,
            )
            for m in idle[: active - want]:
                m.state = MemberState.RETIRING
                self._spawn(self._retire_member(m))

    # ------------------------------------------------------------------ #
    #  Pool actions                                                        #
    # ------------------------------------------------------------------ #

    def _require_manual(self, what: str) -> None:
        if self._autoscale.mode != "manual":
            raise RuntimeError(f"{what} needs AutoscaleConfig(mode='manual')")

    @action
    async def add_actors(self, n: int) -> Dict[str, Any]:
        """Manual mode: launch ``n`` more actors (up to ``max_actors``). Returns at once with
        `get_status`; new actors show up in ``ready`` (and in `call_all`) once ready."""
        self._require_manual("add_actors")
        live = [m for m in self._members.values() if m.state is not MemberState.RETIRING]
        count = max(min(n, self._autoscale.max_actors - len(live)), 0)
        for _ in range(count):
            self._launch_member()
        return self._status()

    @action
    async def remove_actors(self, n: int) -> Dict[str, Any]:
        """Manual mode: retire ``n`` actors (down to ``min_actors``): ones still starting
        first, then the least busy, newest first. Work they are doing is cut off: calls
        through the pool fail with ActorLost. Returns `get_status`."""
        self._require_manual("remove_actors")
        live = [m for m in self._members.values() if m.state is not MemberState.RETIRING]
        excess = min(n, len(live) - self._autoscale.min_actors)
        # Still starting first, then the least busy, then the newest.
        order = sorted(
            live,
            key=lambda m: (m.state is not MemberState.STARTING, m.inflight, -m.launch_number),
        )
        victims = order[: max(excess, 0)]
        for m in victims:
            m.state = MemberState.RETIRING  # now, so nothing new is sent to it
            self._spawn(self._retire_member(m))
        return self._status()

    @action
    async def call_all(
        self, action_name: str, args: tuple = (), kwargs: Optional[dict] = None
    ) -> Dict[str, Any]:
        """Run an action on every ready actor at once; ``{actor name: result}``. E.g.
        ``call_all("get_address")`` to find every inference server. Fails if any of them
        fails."""
        members = self._ready()

        async def one(m: Member):
            m.inflight += 1  # a busy actor is never retired by the load loop
            try:
                return await self._child_handle.call_action(
                    action_name, args, kwargs, actor_id=m.actor_id
                )
            finally:
                m.inflight -= 1
                if m.inflight == 0:
                    m.idle_since = asyncio.get_running_loop().time()

        results = await asyncio.gather(*(one(m) for m in members))
        return {m.name: r for m, r in zip(members, results)}

    def _status(self) -> Dict[str, Any]:
        by_state = {state: [] for state in MemberState}
        for m in self._members.values():
            by_state[m.state].append(m.name)
        return {
            "ready": by_state[MemberState.READY],
            "starting": by_state[MemberState.STARTING],
            "retiring": by_state[MemberState.RETIRING],
            "lost": dict(self._lost),
        }

    @action
    async def get_status(self) -> Dict[str, Any]:
        """The pool's actors by name: ``ready``, ``starting``, ``retiring`` (lists), and
        ``lost`` -- every actor dropped since the pool started because it stopped answering
        heartbeats or never became ready, with why (retired actors are not lost)."""
        return self._status()

    @action
    async def stop(self, _sender_id: str = None, _req_id: str = None):
        self.logger.info("ActorPool stop called")
        if self._scaler_task is not None:
            self._scaler_task.cancel()
            await asyncio.gather(self._scaler_task, return_exceptions=True)
        if self._child_handle is not None:
            members = [m for m in self._members.values() if m.state is not MemberState.RETIRING]
            self.logger.info(f"Stopping {len(members)} children")
            for m in members:
                self._spawn(self._retire_member(m))
            # Retires and watchers end as the children confirm (or are lost); whatever is
            # still waiting after child_stop_timeout is cancelled.
            pending = [t for t in self._background if t is not asyncio.current_task()]
            done, still = (
                await asyncio.wait(pending, timeout=self._child_stop_timeout)
                if pending
                else (set(), set())
            )
            for t in still:
                t.cancel()
            await asyncio.gather(*still, return_exceptions=True)
            await self._child_handle.close()
        if self._cluster_client is not None:
            try:
                await asyncio.to_thread(self._cluster_client.teardown)
            except Exception:
                pass
        await self._finalize_stop(_sender_id, _req_id)
