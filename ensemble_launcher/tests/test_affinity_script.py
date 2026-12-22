"""Regression tests for ``gen_affinity_bash_script_2`` (issue #49).

Executes the generated script with a real ``/bin/bash`` and a fake
``hostname`` wrapper on ``PATH`` so the test exercises the actual
failure modes:

* ``${AVAILABLE_GPUS_${hname}}`` is a bash ``bad substitution``;
* dotted/hyphenated HPC hostnames are not valid shell identifiers.
"""

import re
import subprocess

import pytest

from ensemble_launcher.executors.utils import gen_affinity_bash_script_2

pytestmark = pytest.mark.core


HOSTS = [
    "node0",
    "x3001c0s13b0n0.hsn.cm.polaris.alcf.anl.gov",
    "aurora-node-01",
]


def _safe_key(hostname):
    return re.sub(r"[^A-Za-z0-9_]", "_", hostname)


def _write_fake_hostname(tmp_path, hostname):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    wrapper = bindir / "hostname"
    wrapper.write_text(f"#!/bin/bash\nprintf %s {hostname!r}\n")
    wrapper.chmod(0o755)
    return bindir


def _run_script(script, bindir, env):
    script_path = bindir.parent / "aff2.sh"
    script_path.write_text(script)
    script_path.chmod(0o755)
    full_env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(bindir.parent),
    }
    full_env.update(env)
    return subprocess.run(
        [str(script_path), "env"],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=10,
    )


def _exported_gpus(proc_stdout, var_name):
    for line in proc_stdout.splitlines():
        if line.startswith(f"{var_name}="):
            raw = line.split("=", 1)[1]
            return [tok for tok in re.split(r"[\s,]+", raw) if tok]
    return None


@pytest.mark.parametrize("hostname", HOSTS)
@pytest.mark.parametrize("rank_var", ["MPI_LOCALRANKID", "PALS_LOCAL_RANKID"])
def test_script2_slices_per_host_gpus(tmp_path, hostname, rank_var):
    script = gen_affinity_bash_script_2(4, 2, "CUDA_VISIBLE_DEVICES")
    bindir = _write_fake_hostname(tmp_path, hostname)
    key = "AVAILABLE_GPUS_" + _safe_key(hostname)
    env = {key: "10,20,30,40"}

    r0 = _run_script(script, bindir, {**env, rank_var: "0"})
    r1 = _run_script(script, bindir, {**env, rank_var: "1"})

    assert "bad substitution" not in r0.stderr.lower(), r0.stderr
    assert "bad substitution" not in r1.stderr.lower(), r1.stderr
    assert r0.returncode == 0, r0.stderr
    assert r1.returncode == 0, r1.stderr

    assert _exported_gpus(r0.stdout, "CUDA_VISIBLE_DEVICES") == ["10", "20"]
    assert _exported_gpus(r1.stdout, "CUDA_VISIBLE_DEVICES") == ["30", "40"]


def test_script2_sets_ze_affinity_flags_for_ze_selector(tmp_path):
    script = gen_affinity_bash_script_2(2, 2, "ZE_AFFINITY_MASK")
    bindir = _write_fake_hostname(tmp_path, "aurora-node-01")
    key = "AVAILABLE_GPUS_" + _safe_key("aurora-node-01")
    env = {
        key: "0,1",
        "PALS_LOCAL_RANKID": "0",
    }
    proc = _run_script(script, bindir, env)
    assert "bad substitution" not in proc.stderr.lower(), proc.stderr
    assert proc.returncode == 0, proc.stderr
    assert "ZE_FLAT_DEVICE_HIERARCHY=FLAT" in proc.stdout
    assert "ZE_ENABLE_PCI_ID_DEVICE_ORDER=1" in proc.stdout
    assert _exported_gpus(proc.stdout, "ZE_AFFINITY_MASK") == ["0"]
