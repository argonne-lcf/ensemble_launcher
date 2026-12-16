"""The actor the pool runs. It lives in its own module, not in the script: the cluster's
process pool ships it with plain pickle, which can't find a class defined in ``__main__``."""

import time

from ensemble_launcher.ensemble.actor import PrivateActor, action


class TestActor(PrivateActor):
    @action
    def act(self, duration: float) -> float:
        time.sleep(duration)
        return duration
