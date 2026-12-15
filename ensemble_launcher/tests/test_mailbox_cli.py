"""The mailbox CLI: el submit / run / status / wait / result / ls / cancel against a local
cluster and a bridge, and `el start` / `el stop` starting and stopping a bridge."""

import json
import os
import subprocess
import sys
import time
import uuid

import pytest
from test_mailbox_bridge import _bridge, _Running, start_cluster_worker
from typer.testing import CliRunner

from ensemble_launcher.cli import el

pytestmark = pytest.mark.core

runner = CliRunner()


@pytest.fixture(scope="module")
def cluster():
    ckpt = os.path.join("/tmp", f"ckpt_{uuid.uuid4()}")
    proc = start_cluster_worker(ckpt)
    yield ckpt
    proc.terminate()
    proc.join(timeout=10)


@pytest.fixture
def served(redis_url, cluster, tmp_path, monkeypatch):
    """A bridge on the cluster; the CLI finds the mailbox through EL_MAILBOX."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EL_MAILBOX", redis_url)
    running = _Running(_bridge(redis_url, cluster, "cli"))
    yield redis_url
    running.stop()


def _el(*args):
    return runner.invoke(el, list(args))


def test_run_exit_codes_and_output(served):
    r = _el("run", "--", "bash", "-c", "echo out; echo err >&2")
    assert r.exit_code == 0, r.output
    assert "out" in r.stdout and "err" in r.stderr

    r = _el("run", "--", "false")
    assert r.exit_code == 1
    assert "return code 1" in r.stderr

    r = _el("run", "--timeout", "0.5", "--", "sleep", "5")
    assert r.exit_code == 124


def test_run_env_and_cwd(served, tmp_path):
    (tmp_path / "wd").mkdir()
    r = _el("run", "--env", "FOO=bar", "--cwd", "wd", "--", "bash", "-c", "echo $FOO; pwd")
    assert r.exit_code == 0, r.output
    lines = r.stdout.split()
    assert lines[0] == "bar"
    assert os.path.realpath(lines[1]) == os.path.realpath(tmp_path / "wd")


def test_submit_wait_result_status_ls(served):
    r = _el("submit", "--name", "first", "--", "echo", "hello world")
    assert r.exit_code == 0, r.output
    a = r.stdout.strip()
    b = _el("submit", "--after", a, "--", "echo", "second").stdout.strip()

    r = _el("wait", a, b, "--timeout", "30")
    assert r.exit_code == 0, r.output
    assert r.stdout.split() == [a, "done", b, "done"]

    r = _el("result", a)
    assert r.exit_code == 0 and r.stdout == "hello world\n"

    r = _el("status", "--json", a, b)
    rows = json.loads(r.stdout)
    assert [x["name"] for x in rows] == ["first", b]
    assert [x["state"] for x in rows] == ["done", "done"]
    assert rows[1]["after"] == [a]

    assert _el("status", "t-unknown").exit_code == 1

    r = _el("ls", "--limit", "2")
    assert r.exit_code == 0 and b in r.stdout and a in r.stdout


def test_cancel(served):
    s = _el("submit", "--", "sleep", "3").stdout.strip()
    d = _el("submit", "--after", s, "--", "true").stdout.strip()
    r = _el("cancel", d)
    assert r.exit_code == 0 and "cancelled" in r.stdout
    time.sleep(0.5)  # the bridge has taken s
    assert _el("cancel", s).exit_code == 1
    assert _el("wait", d, "--timeout", "5").exit_code == 1  # cancelled is not done


def test_submit_rejects_unknown_dependency_and_bad_env(served):
    assert _el("submit", "--after", "t-nope", "--", "true").exit_code == 2
    assert _el("submit", "--env", "NOEQUALS", "--", "true").exit_code == 2
    assert _el("submit").exit_code == 2  # no command


def _batch(*args):
    """Submit a batch: el submit-batch prints only its id."""
    r = _el("submit-batch", *args)
    assert r.exit_code == 0, r.output
    (batch,) = r.stdout.split()
    return batch


def _task_ids(batch):
    """The batch's task ids, in submit order (from el ls --batch)."""
    r = _el("ls", "--batch", batch, "--limit", "1000000")
    assert r.exit_code == 0, r.output
    return [line.split()[0] for line in r.stdout.splitlines()[1:]]


def test_submit_batch_wait_status_ls(served):
    batch = _batch("--param", "x=1,2,3", "--name", "echo-{x}", "--", "echo", "{x}")
    ids = _task_ids(batch)
    assert len(ids) == 3 and len(set(ids)) == 3  # task ids: their uids
    assert all(len(i) == 32 and int(i, 16) >= 0 for i in ids + [batch])

    r = _el("wait", "--batch", batch, "--timeout", "60")
    assert r.exit_code == 0, r.output
    assert r.stdout.strip() == "3 tasks: 3 done"
    assert [_el("result", i).stdout for i in ids] == ["1\n", "2\n", "3\n"]

    r = _el("status", "--batch", batch, "--json", "--tasks")
    out = json.loads(r.stdout)
    assert out["n"] == 3 and out["finished"] and out["counts"] == {"done": 3}
    assert [t["name"] for t in out["tasks"]] == ["echo-1", "echo-2", "echo-3"]

    r = _el("ls", "--batch", batch, "--limit", "2", "--offset", "1")
    assert [line.split()[0] for line in r.stdout.splitlines()[1:]] == ids[1:]


def test_submit_batch_relations(served):
    ids = _task_ids(_batch("--relation", "one-to-one", "-p", "a=1,2", "-p", "b=x,y", "--",
                           "echo", "{a}{b}"))  # fmt: skip
    assert len(ids) == 2
    ids = _task_ids(_batch("-p", "a=1,2", "-p", "b=x,y", "--", "echo", "{a}{b}"))
    assert len(ids) == 4
    assert _el("wait", *ids, "--timeout", "60").exit_code == 0
    assert [_el("result", i).stdout for i in ids] == ["1x\n", "1y\n", "2x\n", "2y\n"]


def test_submit_batch_bad_input(served):
    assert _el("submit-batch", "-p", "a", "--", "echo").exit_code == 2  # no =
    assert _el("submit-batch", "-p", "nnodes=1,2", "--", "echo").exit_code == 2  # reserved
    assert _el("submit-batch", "--relation", "one-to-one", "-p", "a=1,2", "-p", "b=1",
               "--", "echo", "{a}{b}").exit_code == 2  # lengths differ  # fmt: skip
    assert _el("submit-batch", "-p", "a=linspace(1,2)", "--", "echo", "{a}").exit_code == 2
    assert _el("submit-batch", "-p", "a=1").exit_code == 2  # no command
    assert _el("status", "--batch", "nope").exit_code == 1
    assert _el("status").exit_code == 2  # neither ids nor --batch


def test_cancel_batch(served):
    s = _el("submit", "--", "sleep", "30").stdout.strip()
    batch = _batch("--after", s, "-p", "x=1,2,3", "--", "echo", "{x}")
    r = _el("cancel", "--batch", batch)
    assert r.exit_code == 0 and r.stdout.strip() == "cancelled 3 of 3"
    r = _el("wait", "--batch", batch, "--timeout", "5")
    assert r.exit_code == 1 and r.stdout.strip() == "3 tasks: 3 cancelled"
    _el("cancel", s)


def test_after_batch(served):
    """--after takes a batch id: the dependent runs once every task of the batch is done,
    and fails if one of them didn't succeed."""
    first = _batch("-p", "x=1,2", "--", "echo", "{x}")
    then = _el("submit", "--after", first, "--", "echo", "then").stdout.strip()
    r = _el("wait", then, "--timeout", "60")
    assert r.exit_code == 0, r.output
    assert _el("result", then).stdout == "then\n"
    rec = json.loads(_el("status", "--json", then).stdout)[0]
    assert rec["after"] == [first]

    bad = _batch("-p", "x=0,1", "--", "sh", "-c", "exit {x}")  # the second task fails
    dep = _batch("--after", bad, "-p", "y=1,2", "--", "echo", "{y}")
    r = _el("wait", "--batch", dep, "--timeout", "60")
    assert r.exit_code == 1 and r.stdout.strip() == "2 tasks: 2 failed"


def test_submit_batch_from_file(served, tmp_path):
    (tmp_path / "ens.json").write_text(json.dumps({"ensembles": {"sweep": {
        "nnodes": 1, "relation": "many-to-many", "cmd_template": "echo {a} {b}",
        "a": [1, 2], "b": ["x", "y"]}}}))  # fmt: skip
    batch = _batch("-f", "ens.json")
    ids = _task_ids(batch)
    r = _el("wait", "--batch", batch, "--timeout", "60")
    assert r.exit_code == 0 and r.stdout.strip() == "4 tasks: 4 done"
    assert _el("result", ids[3]).stdout == "2 y\n"
    # el submit -f is unchanged: one id per line
    r = _el("submit", "-f", "ens.json")
    assert r.exit_code == 0 and len(r.stdout.split()) == 4


def test_call_function(served):
    """--call runs an importable function (here from the stdlib, which the worker can
    import), with JSON arguments and keywords; `run` prints its return value."""
    r = _el("run", "--call", "math:pow", "--", "2", "10")
    assert r.exit_code == 0, r.output
    assert r.stdout.strip() == "1024.0"

    r = _el("run", "--call", "json:dumps", "--", "[1, 2]", "indent=null")
    assert r.exit_code == 0 and r.stdout.strip() == "'[1, 2]'"

    r = _el("run", "--call", "os.path:join", "--", "a", "b")
    assert r.exit_code == 0 and r.stdout.strip() == "'a/b'"

    r = _el("run", "--call", "math:sqrt", "--", "-1")
    assert r.exit_code == 1 and "math domain error" in r.stderr

    tid = _el("submit", "--call", "math:floor", "--", "2.7").stdout.strip()
    assert _el("wait", tid, "--timeout", "60").exit_code == 0
    assert _el("result", tid).stdout.strip() == "2"


def test_call_batch(served):
    batch = _batch("--call", "math:pow", "-p", "x=1,2,3", "--", "{x}", "2")
    ids = _task_ids(batch)
    assert _el("wait", "--batch", batch, "--timeout", "60").exit_code == 0
    assert [_el("result", i).stdout.strip() for i in ids] == ["1.0", "4.0", "9.0"]


def test_call_bad_input(served, tmp_path):
    (tmp_path / "el_call_mod_c.py").write_text("x = 1\nf = lambda: 1\n")
    assert _el("submit", "--call", "no_such_module_zz:f").exit_code == 2
    assert _el("submit", "--call", "el_call_mod_c:missing").exit_code == 2
    assert _el("submit", "--call", "el_call_mod_c:x").exit_code == 2  # not callable
    assert _el("submit", "--call", "el_call_mod_c:f").exit_code == 2  # a lambda: no name
    assert _el("submit", "--call", "nocolon").exit_code == 2
    assert _el("submit", "--call", "math:pow", "--stdout", "o.txt").exit_code == 2


def test_no_mailbox_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EL_MAILBOX", raising=False)
    monkeypatch.delenv("EL_CHECKPOINT_DIR", raising=False)
    assert _el("ls").exit_code == 2


def _ps_alive(pid: int) -> bool:
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(out.stdout.strip()) and not out.stdout.strip().startswith("Z")


def test_el_start_runs_bridge_and_el_stop_stops_it(redis_url, tmp_path):
    """`el start` with a mailbox config starts a bridge that runs `el run`'s task; `el stop`
    leaves neither the bridge nor the launcher running."""
    ckpt = str(tmp_path / "ckpt")
    (tmp_path / "cfg.json").write_text(json.dumps({
        "cluster": True, "checkpoint_dir": ckpt, "result_flush_interval": 0.1,
        "mailbox": {"url": redis_url, "heartbeat_s": 1, "dead_after_s": 3},
    }))  # fmt: skip
    (tmp_path / "sys.json").write_text(json.dumps({"name": "local", "ncpus": 2,
                                                   "cpus": [1, 2]}))  # fmt: skip
    (tmp_path / "ens.json").write_text(json.dumps({"ensembles": {"warm": {
        "nnodes": 1, "ppn": 1, "relation": "one-to-one", "cmd_template": "echo {x}",
        "x": [1]}}}))  # fmt: skip
    el_cmd = [sys.executable, "-m", "ensemble_launcher.cli"]
    # `el start` itself stays up while the launcher runs (it joins its child at exit)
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
        assert (tmp_path / ".el" / "mailbox.json").stat().st_mode & 0o777 == 0o600
        assert json.loads((tmp_path / ckpt / "mailbox.json").read_text())["url"] == redis_url
        (bridge_pid,) = [int(x) for x in bridges.read_text().split()]
        launcher_pid = int((tmp_path / ".el" / "launcher.pid").read_text())

        r = subprocess.run(el_cmd + ["run", "--timeout", "60", "--", "echo", "via-bridge"],
                           cwd=tmp_path, capture_output=True, text=True)  # fmt: skip
        assert r.returncode == 0, r.stderr
        assert r.stdout == "via-bridge\n"

        r = subprocess.run(el_cmd + ["stop"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        deadline = time.monotonic() + 30
        while (_ps_alive(bridge_pid) or _ps_alive(launcher_pid)) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _ps_alive(bridge_pid), "bridge still running after el stop"
        assert not _ps_alive(launcher_pid), "launcher still running after el stop"
        assert not bridges.exists()
    finally:
        start.wait(timeout=60)
