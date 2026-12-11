"""The mailbox's server run by EL: `RedisMailboxServer`, `el mailbox start / stop / status /
url`, and `el start` starting one when its MailboxConfig has no url."""

import json
import os
import shutil
import subprocess
import sys
import time

import pytest
from typer.testing import CliRunner

from ensemble_launcher.cli import el
from ensemble_launcher.ensemble.ensemble import encode_task
from ensemble_launcher.mailbox import create_mailbox_client, create_mailbox_server
from ensemble_launcher.orchestrator import make_task

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(shutil.which("redis-server") is None, reason="redis-server not installed"),
]
pytest.importorskip("redis")

runner = CliRunner()


@pytest.fixture
def server(tmp_path):
    s = create_mailbox_server("redis", str(tmp_path / "mb"))
    yield s
    s.stop()


def test_start_is_idempotent_and_restart_keeps_url_and_tasks(server):
    assert server.status() is None
    info = server.start(bind="127.0.0.1")
    assert info.backend == "redis" and info.pid
    assert server.start(bind="127.0.0.1").pid == info.pid  # already running: same server
    settings = json.load(open(os.path.join(server.dir, "server.json")))
    assert settings["backend"] == "redis"
    assert os.stat(os.path.join(server.dir, "server.json")).st_mode & 0o777 == 0o600

    with create_mailbox_client(info.url) as mb:
        (tid,) = mb.put([encode_task(make_task("echo", args=("hi",)))])

    assert server.stop()
    assert server.status() is None and not server.stop()

    again = server.start(bind="127.0.0.1")
    assert again.url == info.url and again.pid != info.pid
    with create_mailbox_client(again.url) as mb:
        assert mb.status([tid])[0].state.value == "queued"  # kept on disk


def test_password_required(server):
    import redis

    info = server.start(bind="127.0.0.1")
    port = int(info.address.rsplit(":", 1)[1])
    with pytest.raises(redis.AuthenticationError):
        redis.Redis(host="127.0.0.1", port=port).ping()


def test_backend_is_per_dir(tmp_path):
    with pytest.raises(ValueError, match="can't run a server"):
        create_mailbox_server("nope", str(tmp_path / "a"))
    d = tmp_path / "b"
    d.mkdir()
    (d / "server.json").write_text(json.dumps({"backend": "redis"}))
    with pytest.raises(ValueError, match="holds a 'redis' mailbox"):
        create_mailbox_server("other", str(d))
    assert create_mailbox_server(None, str(d)).backend == "redis"


def test_cli_mailbox_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EL_MAILBOX", raising=False)
    monkeypatch.delenv("EL_CHECKPOINT_DIR", raising=False)
    try:
        assert runner.invoke(el, ["mailbox", "status"]).exit_code == 1
        r = runner.invoke(el, ["mailbox", "start", "--bind", "127.0.0.1"])
        assert r.exit_code == 0, r.output
        assert "started" in r.stdout
        assert "already running" in runner.invoke(el, ["mailbox", "start"]).stdout

        url = runner.invoke(el, ["mailbox", "url"]).stdout.strip()
        assert json.loads((tmp_path / ".el" / "mailbox.json").read_text())["url"] == url

        # the CLI finds it through ./.el/mailbox.json; a task can wait for a cluster
        tid = runner.invoke(el, ["submit", "--", "true"]).stdout.strip()
        r = runner.invoke(el, ["mailbox", "status"])
        assert r.exit_code == 0 and "queued 1" in r.stdout
        assert runner.invoke(el, ["status", tid]).exit_code == 0

        assert runner.invoke(el, ["mailbox", "stop"]).exit_code == 0
        assert runner.invoke(el, ["mailbox", "stop"]).exit_code == 1
    finally:
        runner.invoke(el, ["mailbox", "stop"])


def test_el_start_starts_the_mailbox_and_el_stop_keeps_it(tmp_path):
    """MailboxConfig without a url: `el start` starts the mailbox server (none was running),
    its bridge runs `el run`'s task, and `el stop` leaves the mailbox running."""
    ckpt = str(tmp_path / "ckpt")
    (tmp_path / "cfg.json").write_text(json.dumps({
        "cluster": True, "checkpoint_dir": ckpt, "result_flush_interval": 0.1,
        "mailbox": {"heartbeat_s": 1, "dead_after_s": 3},
    }))  # fmt: skip
    (tmp_path / "sys.json").write_text(json.dumps({"name": "local", "ncpus": 2,
                                                   "cpus": [1, 2]}))  # fmt: skip
    (tmp_path / "ens.json").write_text(json.dumps({"ensembles": {"warm": {
        "nnodes": 1, "ppn": 1, "relation": "one-to-one", "cmd_template": "echo {x}",
        "x": [1]}}}))  # fmt: skip
    el_cmd = [sys.executable, "-m", "ensemble_launcher.cli"]
    server = create_mailbox_server(None, str(tmp_path / ".el" / "mailbox"))
    start = subprocess.Popen(
        el_cmd + ["start", "ens.json", "--system-config-file", "sys.json",
                  "--launcher-config-file", "cfg.json"],  # fmt: skip
        cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        bridges = tmp_path / ".el" / "bridges.pid"
        deadline = time.monotonic() + 60
        while not bridges.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert bridges.exists(), "el start wrote no bridges.pid"
        info = server.status()
        assert info is not None, "el start did not start the mailbox"

        r = subprocess.run(el_cmd + ["run", "--timeout", "60", "--", "echo", "auto"],
                           cwd=tmp_path, capture_output=True, text=True)  # fmt: skip
        assert r.returncode == 0, r.stderr
        assert r.stdout == "auto\n"

        r = subprocess.run(el_cmd + ["stop"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "mailbox keeps running" in r.stdout
        start.wait(timeout=60)
        assert server.status() is not None
    finally:
        if start.poll() is None:
            subprocess.run(el_cmd + ["stop"], cwd=tmp_path, capture_output=True)
            start.wait(timeout=60)
        server.stop()
