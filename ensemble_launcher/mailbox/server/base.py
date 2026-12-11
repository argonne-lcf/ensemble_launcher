"""The mailbox's server, run by EL: ``el mailbox start`` / ``stop`` / ``status`` (and by
``el start`` when its `MailboxConfig` has no ``url`` and no server is running).

Each backend has two halves, registered under one name in ``registry.py``: a `MailboxClient`
(how a process talks to the mailbox) and a `MailboxServer` (how EL runs the server that keeps
it). A server keeps everything in its data dir (default ``./.el/mailbox``): its data, so
queued tasks survive a restart, and ``server.json`` (mode 0600), which names the backend and
holds what a restart needs to give the same URL. A backend with no server to run (one that
uses a server you run yourself) registers only a client.
"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Optional

DEFAULT_DIR = os.path.join(".el", "mailbox")
SERVER_JSON = "server.json"


@dataclass
class ServerInfo:
    """A running mailbox server."""

    backend: str
    url: str  # what `create_mailbox_client` takes; may hold a password
    dir: str  # absolute data dir
    pid: Optional[int]
    address: str  # host:port, for display


class MailboxServer(ABC):
    """Runs one backend's server from a data dir. ``start`` is idempotent (a running server
    is returned as is) and a restart keeps the URL and the data."""

    backend: ClassVar[str]

    def __init__(self, data_dir: str = DEFAULT_DIR):
        self.dir = data_dir

    @abstractmethod
    def start(self, **options) -> ServerInfo:
        """Start the server (or return the running one). Options are the backend's own."""

    @abstractmethod
    def stop(self, timeout: float = 30.0) -> bool:
        """Stop it, keeping its data. False if it wasn't running."""

    @abstractmethod
    def status(self) -> Optional[ServerInfo]:
        """The running server, or None."""

    # -- server.json: {"backend": ..., **the backend's settings} --

    def read_settings(self) -> Optional[dict]:
        return read_settings(self.dir)

    def write_settings(self, settings: dict) -> None:
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        path = os.path.join(self.dir, SERVER_JSON)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({**settings, "backend": self.backend}, f)
        os.chmod(path, 0o600)


def read_settings(data_dir: str) -> Optional[dict]:
    path = os.path.join(data_dir, SERVER_JSON)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
