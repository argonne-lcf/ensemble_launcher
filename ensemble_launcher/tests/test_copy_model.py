"""copy_model: `sync_to_root` with real rsync, and `ascatter_to_hosts` with a stand-in MPI
launcher (a real scatter needs two nodes: on one, every rank reads and writes one file)."""

import asyncio
import os
import shutil
import stat
import sys

import pytest

from ensemble_launcher.config import MPIConfig
from ensemble_launcher.inference import copy_model

pytestmark = pytest.mark.core

MODEL = "org/m"


def _fake_hf_cache(root):
    """``{root}/hub/models--org--m`` laid out like a HuggingFace cache: blobs, and a
    snapshot of relative symlinks to them."""
    model_dir = os.path.join(root, "hub", "models--org--m")
    os.makedirs(os.path.join(model_dir, "blobs"))
    snap = os.path.join(model_dir, "snapshots", "abc123")
    os.makedirs(snap)
    for name, data in [("w0", os.urandom(1 << 20)), ("cfg", b'{"hidden": 8}')]:
        with open(os.path.join(model_dir, "blobs", name), "wb") as f:
            f.write(data)
    os.symlink("../../blobs/w0", os.path.join(snap, "model.safetensors"))
    os.symlink("../../blobs/cfg", os.path.join(snap, "config.json"))
    return model_dir


@pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")
def test_sync_to_root_rsync(tmp_path):
    src = _fake_hf_cache(str(tmp_path / "shared"))
    local = str(tmp_path / "local")
    copy_model.sync_to_root(MODEL, str(tmp_path / "shared"), local)

    dst = os.path.join(local, "hub", "models--org--m")
    link = os.path.join(dst, "snapshots", "abc123", "model.safetensors")
    assert os.path.islink(link) and os.readlink(link) == "../../blobs/w0"
    with open(link, "rb") as a, open(os.path.join(src, "blobs", "w0"), "rb") as b:
        assert a.read() == b.read()  # the link resolves inside the copy

    mtime = os.stat(os.path.join(dst, "blobs", "w0")).st_mtime_ns
    copy_model.sync_to_root(MODEL, str(tmp_path / "shared"), local)  # again: nothing to do
    assert os.stat(os.path.join(dst, "blobs", "w0")).st_mtime_ns == mtime

    with pytest.raises(RuntimeError, match="nothing to copy"):
        copy_model.sync_to_root("org/missing", str(tmp_path / "shared"), local)
    with pytest.raises(ValueError, match="sync tool"):
        copy_model.sync_to_root(MODEL, str(tmp_path / "shared"), local, tool="scp")


def _fake_launcher(tmp_path, body):
    """An executable standing in for mpirun: records its arguments, then runs ``body``."""
    path = tmp_path / "fake_mpirun"
    path.write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/args"\n{body}\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return MPIConfig(launcher=str(path))


@pytest.mark.asyncio
async def test_ascatter_to_hosts_command(tmp_path):
    cfg = _fake_launcher(tmp_path, "exit 0")
    await copy_model.ascatter_to_hosts(
        MODEL, "/tmp/mc", "src", ["n1", "src", "n2", "n1"], mpi_config=cfg, chunk_size=64
    )
    args = (tmp_path / "args").read_text().split()
    # The source first (rank 0 reads), targets deduplicated, the source not a target.
    assert args[:6] == ["-np", "3", "-ppn", "1", "--hosts", "src,n1,n2"]
    assert args[6] == sys.executable
    assert "_scatter_fn('/tmp/mc', 'org/m', 64, 1)" in " ".join(args)

    (tmp_path / "args").unlink()
    await copy_model.ascatter_to_hosts(MODEL, "/tmp/mc", "src", ["src"], mpi_config=cfg)
    assert not (tmp_path / "args").exists()  # nothing to copy to: no job


@pytest.mark.asyncio
async def test_ascatter_to_hosts_failure_and_cancel(tmp_path):
    cfg = _fake_launcher(tmp_path, "echo boom >&2; exit 3")
    with pytest.raises(RuntimeError, match=r"rc=3[\s\S]*boom"):
        await copy_model.ascatter_to_hosts(MODEL, "/tmp/mc", "src", ["n1"], mpi_config=cfg)

    cfg = _fake_launcher(tmp_path, f'echo $$ > "{tmp_path}/pid"\nexec sleep 30')
    task = asyncio.create_task(
        copy_model.ascatter_to_hosts(MODEL, "/tmp/mc", "src", ["n1"], mpi_config=cfg)
    )
    while not (tmp_path / "pid").exists() or not (tmp_path / "pid").read_text().strip():
        await asyncio.sleep(0.05)
    pid = int((tmp_path / "pid").read_text())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ProcessLookupError):  # killed and reaped
        os.kill(pid, 0)
