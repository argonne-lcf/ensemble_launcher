
from ensemble_launcher.scheduler import AsyncChildrenScheduler
from ensemble_launcher.taskstore import UNASSIGNED

from .async_master import AsyncMaster


class AsyncWorkStealingMaster(AsyncMaster):
    """Work-stealing variant of AsyncMaster: children pull their tasks.

    The scheduler runs in pull mode, so incoming tasks wait in its pool. Each child sends
    TaskRequests; ``scheduler.request(child, n)`` places up to ``n`` tasks on that child's
    outbox (the base master's one child-message consumer serves them), and the per-child
    sender sends them. Everything else -- starting, routing input, stopping -- is the base
    AsyncMaster.
    """

    type = "AsyncWorkStealingMaster"
    _placement = AsyncChildrenScheduler.PULL

    # ------------------------------------------------------------------
    # Child class selection
    # ------------------------------------------------------------------

    def _get_child_class(self) -> type:
        """Return AsyncWorkStealingWorker for leaf level, otherwise delegate to base."""
        if self.level + 1 == self._config.policy_config.nlevels:
            from .async_workstealing_worker import AsyncWorkStealingWorker

            return AsyncWorkStealingWorker
        return super()._get_child_class()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _lazy_init(self) -> None:
        """Base lazy init, plus a log line with the pool size."""
        await super()._lazy_init()
        self.logger.info(
            f"{self.node_id}: Work-stealing mode — {self._scheduler.tasks.count(UNASSIGNED)} "
            f"tasks in the pool"
        )
