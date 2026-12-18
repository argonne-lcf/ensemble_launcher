"""An `OnlineVLLMPool` whose weight copies are recorded, not run (no rsync, no MPI). In a
module of its own: the cluster imports it by reference, and it needs `inference`."""

import asyncio

from ensemble_launcher.ensemble.actor import action
from ensemble_launcher.inference import OnlineVLLMPool


class StagingPoolForTest(OnlineVLLMPool):
    """``staging_log()`` lists ``("pool_copy",)`` and ``("scatter", hosts)`` in order. A
    scatter takes ``scatter_delay`` seconds; ``fail_scatter`` / ``fail_pool_copy`` make the
    copies fail."""

    def __init__(
        self, *args, scatter_delay=0.5, fail_scatter=False, fail_pool_copy=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._scatter_delay = scatter_delay
        self._fail_scatter = fail_scatter
        self._fail_pool_copy = fail_pool_copy
        self._log = []

    async def _copy_to_pool(self):
        self._log.append(("pool_copy",))
        await asyncio.sleep(0.2)
        if self._fail_pool_copy:
            raise RuntimeError("pool copy failed (test)")

    async def _scatter(self, hosts):
        self._log.append(("scatter", sorted(hosts)))
        await asyncio.sleep(self._scatter_delay)
        if self._fail_scatter:
            raise RuntimeError("scatter failed (test)")

    @action
    def staging_log(self):
        return list(self._log)
