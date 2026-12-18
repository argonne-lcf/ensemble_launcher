"""What a failed actor call raises, and the error info an actor sends back."""

import traceback
from typing import Any, Dict, Optional

_MAX_TRACEBACK_CHARS = 8192


class ActorCallError(Exception):
    """An action failed on the actor (or could not reach it). ``info`` is what the actor
    sent: ``type``, ``message``, ``traceback`` (its tail), ``lost``."""

    def __init__(self, action_name: str, actor_id: Optional[str], info: Dict[str, Any]):
        self.action_name = action_name
        self.actor_id = actor_id
        self.info = info
        text = f"{action_name} on {actor_id} failed: {info.get('type')}: {info.get('message')}"
        if info.get("traceback"):
            text += f"\n--- remote traceback ---\n{info['traceback']}"
        super().__init__(text)


class ActorLost(ActorCallError):
    """The actor stopped answering heartbeats (or its handle closed) before replying. The
    action may or may not have run."""


def error_info(exc: BaseException, lost: bool = False) -> Dict[str, Any]:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    if len(tb) > _MAX_TRACEBACK_CHARS:
        tb = "..." + tb[-_MAX_TRACEBACK_CHARS:]
    return {"type": type(exc).__name__, "message": str(exc), "traceback": tb, "lost": lost}


def lost_info(message: str) -> Dict[str, Any]:
    return {"type": "ActorLost", "message": message, "traceback": "", "lost": True}


def error_from_info(action_name: str, actor_id: Optional[str], info: Any) -> ActorCallError:
    if not isinstance(info, dict):
        info = {"type": "Error", "message": str(info), "traceback": "", "lost": False}
    cls = ActorLost if info.get("lost") else ActorCallError
    return cls(action_name, actor_id, info)
