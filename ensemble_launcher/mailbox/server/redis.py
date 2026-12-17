"""Redis backend's server: `RedisMailboxServer` runs a password-protected ``redis-server``
with an append-only file in the data dir. Settings (``server.json``): port, password, host,
bind -- reused on restart, so the URL stays the same."""

import os
import secrets
import shutil
import signal
import socket
import subprocess
import time
from typing import Optional

from ensemble_launcher.mailbox.server.base import MailboxServer, ServerInfo

_PID_FILE = "redis.pid"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _default_host() -> str:
    """This machine's name if it resolves (other nodes reach the server by it), else
    loopback."""
    name = socket.gethostname()
    try:
        socket.gethostbyname(name)
        return name
    except OSError:
        return "127.0.0.1"


def _url(host: str, port: int, password: str) -> str:
    return f"redis://:{password}@{host}:{port}/0"


def _ping(url: str, timeout: float = 1.0) -> bool:
    import redis

    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=timeout, socket_timeout=timeout)
        try:
            return bool(client.ping())
        finally:
            client.close()
    except redis.RedisError:
        return False


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    stat = out.stdout.strip()
    return bool(stat) and not stat.startswith("Z")


class RedisMailboxServer(MailboxServer):
    backend = "redis"

    def _info(self, settings: dict, pid: Optional[int]) -> ServerInfo:
        url = _url(settings["host"], settings["port"], settings["password"])
        return ServerInfo(self.backend, url, os.path.abspath(self.dir), pid,
                          f"{settings['host']}:{settings['port']}")  # fmt: skip

    def _pid(self) -> Optional[int]:
        path = os.path.join(self.dir, _PID_FILE)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return int(f.read().strip() or 0) or None

    def _local_url(self, settings: dict) -> Optional[str]:
        """Loopback URL when the server runs on this host and listens there: what this host
        checks with, as the URL's host name need not resolve here."""
        bind = settings.get("bind", "")
        if settings.get("started_on") != socket.gethostname():
            return None
        if not any(b in ("0.0.0.0", "*") or b.startswith("127.") for b in bind.split()):
            return None
        return _url("127.0.0.1", settings["port"], settings["password"])

    def status(self) -> Optional[ServerInfo]:
        settings = self.read_settings()
        if settings is None or "port" not in settings:
            return None
        info = self._info(settings, self._pid())
        local = self._local_url(settings)
        return info if _ping(local or info.url) else None

    def start(
        self,
        port: Optional[int] = None,
        bind: str = "0.0.0.0",
        host: Optional[str] = None,
        binary: Optional[str] = None,
        timeout: float = 30.0,
    ) -> ServerInfo:
        """Args:
        port:    default the recorded one, else a free one.
        bind:    address(es) to listen on. ``0.0.0.0`` (default) so compute nodes can reach
                 it; the password guards it. ``127.0.0.1`` for this machine only.
        host:    host name in the URL; default this machine's (``127.0.0.1`` when bound there).
        binary:  the ``redis-server`` binary; default from ``PATH``.
        """
        running = self.status()
        if running is not None:
            return running
        binary = binary or shutil.which("redis-server")
        if binary is None:
            raise FileNotFoundError("redis-server not found on PATH (pass --binary)")

        settings = self.read_settings() or {}
        settings["port"] = port or settings.get("port") or _free_port()
        settings.setdefault("password", secrets.token_hex(16))
        if host is None:
            host = "127.0.0.1" if bind.startswith("127.") else _default_host()
        settings.update(host=host, bind=bind, started_on=socket.gethostname())
        self.write_settings(settings)

        data_dir = os.path.abspath(self.dir)
        # The password goes in a config read from stdin, not on the command line (ps).
        conf = "\n".join([
            f"port {settings['port']}",
            f"bind {bind}",
            f"requirepass {settings['password']}",
            "protected-mode no",
            f"dir {data_dir}",
            "appendonly yes",
            "appendfsync everysec",
            'save ""',
            "daemonize no",
            f"logfile {os.path.join(data_dir, 'redis.log')}",
        ])  # fmt: skip
        proc = subprocess.Popen(
            [binary, "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # outlives the command that started it
        )
        proc.stdin.write(conf.encode() + b"\n")
        proc.stdin.close()
        with open(os.path.join(self.dir, _PID_FILE), "w") as f:
            f.write(str(proc.pid))

        info = self._info(settings, proc.pid)
        check = self._local_url(settings) or info.url
        deadline = time.monotonic() + timeout
        while not _ping(check, timeout=0.5):
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                raise RuntimeError(
                    f"redis-server did not start (see {os.path.join(data_dir, 'redis.log')})"
                )
            time.sleep(0.1)
        return info

    def stop(self, timeout: float = 30.0) -> bool:
        info = self.status()
        if info is None:
            return False
        import redis

        client = redis.Redis.from_url(self._local_url(self.read_settings()) or info.url)
        try:
            client.shutdown()  # flushes the append-only file first
        except redis.RedisError:
            pass  # it closes the connection as it exits; the pid wait below decides
        finally:
            client.close()
        deadline = time.monotonic() + timeout
        while _pid_alive(info.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if _pid_alive(info.pid):
            os.kill(info.pid, signal.SIGKILL)
        try:
            os.remove(os.path.join(self.dir, _PID_FILE))
        except FileNotFoundError:
            pass
        return True
