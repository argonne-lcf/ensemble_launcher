import pytest

from ensemble_launcher.ensemble import Task, TaskStatus

pytestmark = pytest.mark.core


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #


def _make_str_task(**overrides):
    defaults = dict(
        task_id="t-str",
        nnodes=2,
        ppn=4,
        executable="echo hello",
        args=(1, 2),
        kwargs={"x": 3},
        env={"FOO": "bar"},
        cpu_affinity=[0, 1, 2, 3],
        gpu_affinity=["0", "1"],
        executor_name="async_mpi",
        tag="test-tag",
        run_dir="/tmp/test",
        stdout_file="out.log",
        stderr_file="err.log",
    )
    defaults.update(overrides)
    return Task(**defaults)


def _my_fn(x):
    return x * 2


def _make_callable_task(**overrides):
    defaults = dict(
        task_id="t-callable",
        nnodes=1,
        ppn=1,
        executable=_my_fn,
        args=(5,),
        kwargs={"extra": "val"},
        env={"GPU": "0"},
    )
    defaults.update(overrides)
    return Task(**defaults)


# ================================================================== #
#  Message classes — to_bytes / from_bytes                          #
# ================================================================== #

from ensemble_launcher.comm.messages import (  # noqa: E402
    _MSG_REGISTRY,
    Done,
    IResultBatch,
    Message,
    NodeRequest,
    NodeUpdate,
    Result,
    ResultBatch,
    Status,
    Stop,
    TaskRequest,
    TaskUpdate,
)


def _make_result(**overrides):
    defaults = dict(
        data={"accuracy": 0.95, "loss": 0.1},
        task_id="task-42",
        success=True,
        exception=None,
    )
    defaults.update(overrides)
    return Result(**defaults)


def _make_result_batch(n=3):
    results = [_make_result(task_id=f"task-{i}", data={"val": i}) for i in range(n)]
    return ResultBatch.from_results(results)


def _make_task_update():
    t1 = Task(
        task_id="added-1",
        nnodes=1,
        ppn=2,
        executable="echo added",
        args=(1,),
        kwargs={"k": "v"},
    )
    t2 = Task(
        task_id="deleted-1",
        nnodes=1,
        ppn=1,
        executable=_my_fn,
        args=(10,),
    )
    return TaskUpdate.from_tasks([t1], deleted_uids=[t2.uid])


# ------------------------------------------------------------------ #
#  Message base: header only                                           #
# ------------------------------------------------------------------ #


class TestMessageBase:
    def test_message_id_travels_in_the_header(self):
        mid = bytes(range(16))
        for back in (
            Message.from_bytes(Message(message_id=mid).to_bytes()),
            Message.from_byte_array(Message(message_id=mid).to_byte_array()),
        ):
            assert type(back) is Message and back.message_id == mid

    def test_no_message_id_stays_none(self):
        assert Message.from_byte_array(Stop().to_byte_array()).message_id is None

    def test_header_and_record_frames(self):
        frames = Done(nresults=3).to_byte_array()
        assert len(frames) == 2 and len(frames[0]) == 18  # "!H16s" header, "!q" record


# ------------------------------------------------------------------ #
#  TaskUpdate: blob-backed task encoding                               #
# ------------------------------------------------------------------ #

from ensemble_launcher.comm.messages import TaskUpdate as _TU  # noqa: E402
from ensemble_launcher.ensemble import TaskMeta  # noqa: E402
from ensemble_launcher.ensemble.ensemble import META_FIELDS  # noqa: E402


def _wire(msg):
    """A message as the receiver sees it: encoded to frames and decoded again."""
    from ensemble_launcher.comm.messages import Message

    return Message.from_byte_array(msg.to_byte_array())


def _all_fields(t):
    return {f: getattr(t, f) for f in Task.model_fields}


class TestTaskUid:
    def test_uid_is_16_random_bytes(self):
        a, b = _make_str_task(), _make_str_task()
        assert isinstance(a.uid, bytes) and len(a.uid) == 16
        assert a.uid != b.uid  # same task_id, different tasks

    def test_uid_not_in_meta_record(self):
        assert "uid" not in META_FIELDS
        assert not {"executable", "args", "kwargs", "env", "result"} & set(META_FIELDS)


class TestTaskUpdateRoundtrip:
    @pytest.mark.parametrize("make", [_make_str_task, _make_callable_task])
    def test_every_field_survives(self, make):
        t = make(status=TaskStatus.READY, estimated_runtime=2.5, driver_only=True)
        u = _wire(_TU.from_tasks([t]))
        assert u.ntasks == 1
        back = u.task(0)
        got, want = _all_fields(back), _all_fields(t)
        if callable(want["executable"]):
            assert got.pop("executable")(4) == want.pop("executable")(4)
        assert got == want

    def test_executable_by_reference(self):
        t = _make_callable_task(serialize_executable_by_value=False)
        back = _wire(_TU.from_tasks([t])).task(0)
        assert back.executable is _my_fn  # pickled by reference, resolves to the same function
        assert back.args == (5,) and back.kwargs == {"extra": "val"}

    def test_from_tasks_leaves_tasks_untouched(self):
        t = _make_callable_task()
        before = _all_fields(t)
        _TU.from_tasks([t]).to_byte_array()
        assert _all_fields(t) == before
        assert t.executable is _my_fn

    def test_meta_has_every_non_deep_field(self):
        t = _make_str_task()
        m = _wire(_TU.from_tasks([t])).meta(0)
        assert isinstance(m, TaskMeta)
        assert m.uid == t.uid
        for f in META_FIELDS:
            assert getattr(m, f) == getattr(t, f), f
        assert not hasattr(m, "executable")
        assert m.get_resource_requirements() == t.get_resource_requirements()

    def test_uids_read_from_column(self):
        tasks = [_make_str_task(task_id=f"t{i}") for i in range(5)]
        u = _wire(_TU.from_tasks(tasks))
        assert u.uids() == [t.uid for t in tasks]
        assert [u.uid_at(i) for i in range(5)] == [t.uid for t in tasks]

    def test_empty_update(self):
        u = _wire(_TU())
        assert u.ntasks == 0 and u.uids() == [] and u.to_tasks() == []

    def test_deleted_uids_travel(self):
        u = _wire(_TU(deleted_uids=[b"x" * 16]))
        assert u.deleted_uids == [b"x" * 16]

    def test_to_bytes_from_bytes(self):
        from ensemble_launcher.comm.messages import Message

        tasks = [_make_str_task(task_id=f"t{i}", args=(i,)) for i in range(3)]
        u = Message.from_bytes(_TU.from_tasks(tasks, message_id=b"m" * 16).to_bytes())
        assert type(u) is _TU and u.message_id == b"m" * 16
        assert [t.args for t in u.to_tasks()] == [(0,), (1,), (2,)]


class TestTaskUpdateSelectConcat:
    def _tasks(self, n=6):
        return [_make_callable_task(task_id=f"t{i}", args=(i,)) for i in range(n)]

    def test_select_keeps_given_order(self):
        tasks = self._tasks()
        u = _wire(_TU.from_tasks(tasks))
        s = _wire(u.select([4, 0, 1, 2]))
        assert s.uids() == [tasks[i].uid for i in (4, 0, 1, 2)]
        assert [t.args for t in s.to_tasks()] == [(4,), (0,), (1,), (2,)]

    def test_select_contiguous_and_empty(self):
        tasks = self._tasks()
        u = _wire(_TU.from_tasks(tasks))
        assert [t.task_id for t in u.select([2, 3, 4]).to_tasks()] == ["t2", "t3", "t4"]
        assert u.select([]).ntasks == 0

    def test_concat_of_selections(self):
        tasks = self._tasks()
        u = _wire(_TU.from_tasks(tasks))
        c = _wire(_TU.concat([u.select([5, 3]), u.select([0]), _TU()]))
        assert c.uids() == [tasks[i].uid for i in (5, 3, 0)]
        assert [c.meta(i).task_id for i in range(3)] == ["t5", "t3", "t0"]
        assert c.task(2).executable(3) == 6


# ------------------------------------------------------------------ #
#  Result batches: blob-backed result encoding                         #
# ------------------------------------------------------------------ #


def _results(n=4):
    return [
        Result(uid=bytes([i]) * 16, task_id=f"task-{i}", data={"val": i},
               success=i % 2 == 0, exception=None if i % 2 == 0 else f"err {i}")
        for i in range(n)
    ]  # fmt: skip


class TestResultBatches:
    @pytest.mark.parametrize("cls", [ResultBatch, IResultBatch])
    def test_roundtrip(self, cls):
        rs = _results()
        b = _wire(cls.from_results(rs))
        assert type(b) is cls and b.nresults == 4
        assert list(b.rows()) == [(r.uid, r.success) for r in rs]
        got = [(r.uid, r.task_id, r.data, r.success, r.exception) for r in b.data]
        assert got == [(r.uid, r.task_id, r.data, r.success, r.exception) for r in rs]

    def test_select_and_concat(self):
        rs = _results(5)
        b = _wire(IResultBatch.from_results(rs))
        c = _wire(
            ResultBatch.concat([b.select([3, 1]), IResultBatch.from_results([]), b.select([0])])
        )
        assert type(c) is ResultBatch
        assert [r.task_id for r in c.data] == ["task-3", "task-1", "task-0"]

    def test_to_dict_keyed_by_user_task_id(self):
        d = _wire(ResultBatch.from_results(_results(2))).to_dict()
        assert set(d) == {"task-0", "task-1"} and d["task-1"]["exception"] == "err 1"

    def test_large_numpy_payload(self):
        import numpy as np

        arr = np.arange(1_000_000, dtype=np.float64)
        b = _wire(ResultBatch.from_results([Result(uid=bytes(16), task_id="big", data=arr)]))
        assert np.array_equal(b.data[0].data, arr)

    def test_to_bytes_from_bytes(self):
        b = Message.from_bytes(
            IResultBatch.from_results(_results(3), message_id=b"r" * 16).to_bytes()
        )
        assert type(b) is IResultBatch and b.message_id == b"r" * 16 and b.nresults == 3

    def test_empty(self):
        b = _wire(ResultBatch.from_results([]))
        assert b.nresults == 0 and b.data == [] and list(b.rows()) == []


# ------------------------------------------------------------------ #
#  Metadata-only message types                                         #
# ------------------------------------------------------------------ #


def _job_resource():
    import socket

    from ensemble_launcher.config import SystemConfig
    from ensemble_launcher.scheduler.resource import JobResource, NodeResourceList

    node = NodeResourceList.from_config(SystemConfig(name="local", ncpus=2))
    return JobResource(resources=[node], nodes=[socket.gethostname()])


def _both_ways(msg):
    """The message decoded from frames and from one buffer."""
    return [Message.from_byte_array(msg.to_byte_array()), Message.from_bytes(msg.to_bytes())]


class TestSmallMessages:
    def test_status(self):
        s = Status(nrunning_tasks=5, nfailed_tasks=1, nsuccessful_tasks=10, nfree_cores=8,
                   nfree_gpus=2.5, nremaining_tasks=20, task_throughput=3.14, tag="gpu-pool")  # fmt: skip
        for s2 in _both_ways(s):
            assert s2 == s

    def test_status_tag_longer_than_its_width_is_truncated(self, caplog):
        with caplog.at_level("WARNING"):
            s2 = _both_ways(Status(tag="x" * 40))[0]
        assert s2.tag == "x" * 32 and "truncated" in caplog.text

    @pytest.mark.parametrize(
        "msg", [Stop(), NodeRequest(), Done(nresults=7), TaskRequest(ntasks=5)]
    )
    def test_roundtrip(self, msg):
        for back in _both_ways(msg):
            assert back == msg

    def test_node_update_carries_its_job_resource(self):
        nodes = _job_resource()
        for back in _both_ways(NodeUpdate(nodes=nodes)):
            assert back.nodes.nodes == nodes.nodes
            assert back.nodes.resources[0].cpus == nodes.resources[0].cpus
        assert _both_ways(NodeUpdate())[0].nodes is None

    def test_task_request_carries_its_free_resources(self):
        back = _both_ways(TaskRequest(ntasks=2, free_resources=_job_resource()))[0]
        assert back.ntasks == 2 and back.free_resources.nodes == _job_resource().nodes


# ------------------------------------------------------------------ #
#  Registry dispatch                                                   #
# ------------------------------------------------------------------ #


class TestFromBytesDispatch:
    def test_all_types_in_registry(self):
        from ensemble_launcher.comm.messages import all_messages

        for cls in all_messages:
            assert cls in _MSG_REGISTRY.values(), f"{cls.__name__} missing from registry"

    def test_dispatch_returns_correct_subclass(self):
        cases = [
            (Message(), Message),
            (Status(nrunning_tasks=1), Status),
            (Done(nresults=2), Done),
            (NodeUpdate(), NodeUpdate),
            (_make_result_batch(1), ResultBatch),
            (IResultBatch.from_results([_make_result()]), IResultBatch),
            (_make_task_update(), TaskUpdate),
            (Stop(), Stop),
            (TaskRequest(ntasks=3), TaskRequest),
            (NodeRequest(), NodeRequest),
        ]
        for msg, expected_cls in cases:
            wire = msg.to_bytes()
            restored = Message.from_bytes(wire)
            assert type(restored) is expected_cls, (
                f"Expected {expected_cls.__name__}, got {type(restored).__name__}"
            )

    def test_unknown_type_id_raises(self):
        import struct

        bad = [struct.pack("!H16s", 999, bytes(16)), b""]
        with pytest.raises(ValueError, match="Unknown message type ID"):
            Message.from_byte_array(bad)

    def test_result_is_not_a_message(self):
        assert Result not in _MSG_REGISTRY.values()


# ------------------------------------------------------------------ #
#  One task / one result outside a message (the mailbox's format)      #
# ------------------------------------------------------------------ #

_FIELDS = ("task_id", "nnodes", "ppn", "executable", "args", "kwargs", "env", "executor_name",
           "tag", "run_dir", "stdout_file", "stderr_file")  # fmt: skip


def test_encode_decode_task_shell():
    from ensemble_launcher.ensemble.ensemble import decode_task, encode_task

    t = _make_str_task()
    meta, deep = encode_task(t)
    back = decode_task(b"u" * 16, meta, deep)
    assert back.uid == b"u" * 16
    for f in _FIELDS:
        assert getattr(back, f) == getattr(t, f), f


def test_encode_decode_task_callable_by_value():
    from ensemble_launcher.ensemble.ensemble import decode_task, encode_task

    t = _make_callable_task()
    back = decode_task(b"v" * 16, *encode_task(t))
    assert back.executable(*back.args) == t.executable(*t.args)


def test_encode_decode_task_callable_by_reference():
    from ensemble_launcher.ensemble.ensemble import decode_task, encode_task

    t = _make_callable_task(serialize_executable_by_value=False)
    back = decode_task(b"w" * 16, *encode_task(t))
    assert back.serialize_executable_by_value is False
    assert back.executable is _my_fn


@pytest.mark.parametrize("ok", [True, False])
def test_result_row_round_trip(ok):
    from ensemble_launcher.comm.messages import Result, decode_result_row, encode_result_row

    r = Result(uid=b"r" * 16, task_id="t", data={"a": 1} if ok else None, success=ok,
               exception=None if ok else "boom")  # fmt: skip
    back = decode_result_row(*encode_result_row(r), uid=r.uid)
    assert (back.uid, back.task_id, back.data, back.success, back.exception) == (
        r.uid, r.task_id, r.data, r.success, r.exception)  # fmt: skip
