"""Actor classes for the actor and pool tests, in their own module so spawned processes
(and cluster workers) can import them."""

import asyncio
import time

import cloudpickle

from ensemble_launcher.ensemble.actor import PrivateActor, PublicActor, action


class WorkPrivateActor(PrivateActor):
    @action
    def add(self, a, b):
        return a + b

    @action
    def echo_after(self, x, delay):
        time.sleep(delay)  # sync: runs in the executor, the loop stays free
        return x

    @action
    async def slow(self, t):
        await asyncio.sleep(t)
        return t

    @action
    def fail(self, message):
        raise ValueError(message)

    @action
    async def freeze(self, t):
        time.sleep(t)  # blocks the actor's loop: no heartbeat answers meanwhile
        return t


class WorkPublicActor(PublicActor):
    @action
    def add(self, a, b):
        return a + b

    @action
    async def slow(self, t):
        await asyncio.sleep(t)
        return t


def run_pickled(blob: bytes) -> None:
    """Process target: unpickle an actor and run it."""
    cloudpickle.loads(blob)()
