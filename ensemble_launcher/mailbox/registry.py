"""Mailbox backends by name. A backend registers a `MailboxClient` factory (with the URL
schemes it serves) and, if EL can run its server, a `MailboxServer` class under the same name.
`create_mailbox_client` (URL or `MailboxConfig`) and `create_mailbox_server` build them."""

from typing import Callable, Dict, Optional, Union
from urllib.parse import urlparse

from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.server.base import DEFAULT_DIR, MailboxServer, read_settings


class MailboxRegistry:
    def __init__(self):
        self._backends: Dict[str, Callable[..., MailboxClient]] = {}
        self._schemes: Dict[str, str] = {}
        self._servers: Dict[str, Callable[..., MailboxServer]] = {}

    def register(self, name: str, schemes=()):
        def deco(factory):
            self._backends[name] = factory
            for s in schemes:
                self._schemes[s] = name
            return factory

        return deco

    def register_server(self, name: str):
        """Register the `MailboxServer` (class or factory taking the data dir) of backend
        ``name``."""

        def deco(factory):
            self._servers[name] = factory
            return factory

        return deco

    def create_server(self, name: str, data_dir: str) -> MailboxServer:
        if name not in self._servers:
            raise ValueError(f"EL can't run a server for mailbox backend {name!r}; "
                             f"it can for: {sorted(self._servers)}")  # fmt: skip
        return self._servers[name](data_dir)

    def backend_for_url(self, url: str) -> str:
        scheme = urlparse(url).scheme
        if scheme not in self._schemes:
            raise ValueError(f"No mailbox backend for URL scheme {scheme!r} ({url})")
        return self._schemes[scheme]

    def create(self, name: str, url: str, **kwargs) -> MailboxClient:
        if name not in self._backends:
            raise ValueError(f"Unknown mailbox backend {name!r}; known: {sorted(self._backends)}")
        return self._backends[name](url, **kwargs)


mailbox_registry = MailboxRegistry()


@mailbox_registry.register("redis", schemes=("redis", "rediss", "unix"))
def _redis(url: str, **kwargs) -> MailboxClient:
    from ensemble_launcher.mailbox.client.redis import RedisMailboxClient

    return RedisMailboxClient(url, **kwargs)


@mailbox_registry.register_server("redis")
def _redis_server(data_dir: str) -> MailboxServer:
    from ensemble_launcher.mailbox.server.redis import RedisMailboxServer

    return RedisMailboxServer(data_dir)


def create_mailbox_client(config_or_url: Union[str, "MailboxConfig"], **kwargs) -> MailboxClient:  # noqa: F821
    """A mailbox from a URL (backend by scheme) or a `MailboxConfig`."""
    if isinstance(config_or_url, str):
        return mailbox_registry.create(
            mailbox_registry.backend_for_url(config_or_url), config_or_url, **kwargs
        )
    cfg = config_or_url
    kwargs.setdefault("result_ttl", cfg.result_ttl)
    return mailbox_registry.create(cfg.backend, cfg.url, **kwargs)


def create_mailbox_server(
    backend: Optional[str] = None, data_dir: str = DEFAULT_DIR
) -> MailboxServer:
    """The server of ``data_dir``: of the backend recorded there (a dir is one backend's), else
    of ``backend`` (default ``redis``). A ``backend`` that disagrees with the record raises."""
    recorded = (read_settings(data_dir) or {}).get("backend")
    if recorded and backend and recorded != backend:
        raise ValueError(f"{data_dir} holds a {recorded!r} mailbox, not {backend!r}")
    return mailbox_registry.create_server(recorded or backend or "redis", data_dir)
