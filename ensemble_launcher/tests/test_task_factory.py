"""Ensemble expansion (`expand_ensemble`, `TaskFactory`): the representation shared by
ensemble files and `el submit-batch`."""

import os

import pytest

from ensemble_launcher.ensemble import TaskFactory
from ensemble_launcher.ensemble.ensemble import expand_ensemble, fill_template

pytestmark = pytest.mark.core


def _info(**kw):
    return {"nnodes": 1, "cmd_template": "run {a} {b}", **kw}


def test_many_to_many_is_every_combination_first_list_slowest():
    rows, opts = expand_ensemble("e", _info(relation="many-to-many", a=[1, 2], b=["x", "y", "z"]))
    assert opts == ["a", "b"]
    assert [(r["a"], r["b"]) for r in rows] == [
        (1, "x"), (1, "y"), (1, "z"), (2, "x"), (2, "y"), (2, "z"),
    ]  # fmt: skip
    assert [r["index"] for r in rows] == list(range(6))
    assert all(r["nnodes"] == 1 and r["ppn"] == 1 and r["env"] == {} for r in rows)


def test_one_to_one_zips():
    rows, _ = expand_ensemble("e", _info(relation="one-to-one", a=[1, 2, 3], b=["x", "y", "z"]))
    assert [(r["a"], r["b"]) for r in rows] == [(1, "x"), (2, "y"), (3, "z")]


def test_one_to_one_lengths_must_match():
    with pytest.raises(ValueError, match="one length"):
        expand_ensemble("e", _info(relation="one-to-one", a=[1, 2], b=["x"]))


def test_unknown_relation_and_missing_keys():
    with pytest.raises(ValueError, match="unknown relation"):
        expand_ensemble("e", _info(relation="all", a=[1]))
    with pytest.raises(ValueError, match="cmd_template"):
        expand_ensemble("e", {"nnodes": 1, "relation": "one-to-one"})


def test_linspace_is_parsed():
    rows, _ = expand_ensemble("e", _info(relation="many-to-many", a="linspace(0, 1, 5)", b=[0]))
    assert [r["a"] for r in rows] == [0.0, 0.25, 0.5, 0.75, 1.0]


@pytest.mark.parametrize(
    "bad",
    [
        "linspace(__import__('os').system('touch /tmp/el_pwned'), 1, 2)",
        "linspace(0, 1)",
        "linspace(0, 1, 2.5)",
        "linspace('a', 1, 2)",
        "linspace 0 1 2",
    ],
)
def test_linspace_is_never_evaluated(bad):
    with pytest.raises(ValueError, match="bad linspace"):
        expand_ensemble("e", _info(relation="one-to-one", a=bad, b=[1, 2]))
    assert not os.path.exists("/tmp/el_pwned")


def test_fill_template_leaves_other_braces():
    row = {"a": 3, "b": "x"}
    assert fill_template("echo {a} ${HOME} {c} {b}", row, ["a", "b"]) == "echo 3 ${HOME} {c} x"


def test_task_factory_unchanged():
    tasks = TaskFactory.get_tasks(
        "sweep", _info(relation="many-to-many", a=[1, 2], b=["x", "y"], ppn=2)
    )
    assert list(tasks) == [
        "sweep-0-a-1-b-x", "sweep-1-a-1-b-y", "sweep-2-a-2-b-x", "sweep-3-a-2-b-y",
    ]  # fmt: skip
    t = tasks["sweep-1-a-1-b-y"]
    assert t.executable == "run 1 y" and t.ppn == 2 and t.run_dir == os.getcwd()
