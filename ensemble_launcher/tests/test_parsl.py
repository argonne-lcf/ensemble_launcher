"""Parsl's ``EnsembleExecutor`` (``parsl.executors.el``, upstream in Parsl) against this checkout.

The executor lives in Parsl, not here, so an EL change can break it without any EL test
noticing: 0.2.0 removed ``ClusterClient(n_workers=...)``, which the executor passes, and
``parsl[ensemble]`` could no longer start. These tests run a small Parsl workflow through it.
Skipped when Parsl (or a Parsl without the executor) is not installed; CI installs it.
"""

import os

import pytest

pytest.importorskip("parsl.executors.el")

import parsl  # noqa: E402
from parsl.app.app import bash_app, python_app  # noqa: E402
from parsl.config import Config  # noqa: E402
from parsl.executors import EnsembleExecutor  # noqa: E402

pytestmark = pytest.mark.parsl


@python_app
def square(x):
    return x * x


@python_app
def fail(msg):
    raise ValueError(msg)


@bash_app
def echo_to_file(text, stdout=None):
    return f"echo {text}"


@pytest.fixture(scope="module")
def parsl_el(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("parsl_el")
    config = Config(
        executors=[
            EnsembleExecutor(
                cpus=list(range(min(os.cpu_count() or 1, 4))),
                gpus=[],
                task_executor_name="async_processpool",
                checkpoint_dir=str(run_dir / "checkpoints"),
            )
        ],
        run_dir=str(run_dir / "runinfo"),
    )
    dfk = parsl.load(config)
    try:
        yield run_dir
    finally:
        dfk.cleanup()
        parsl.clear()


def test_python_apps_return_results(parsl_el):
    futures = [square(i) for i in range(20)]
    assert [f.result(timeout=120) for f in futures] == [i * i for i in range(20)]


def test_app_exception_reaches_the_caller(parsl_el):
    with pytest.raises(Exception, match="boom"):
        fail("boom").result(timeout=120)


def test_bash_app_writes_stdout(parsl_el):
    out = parsl_el / "echo.out"
    assert echo_to_file("hello-el", stdout=str(out)).result(timeout=120) == 0
    assert out.read_text().strip() == "hello-el"
