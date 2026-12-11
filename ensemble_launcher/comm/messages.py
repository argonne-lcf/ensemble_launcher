import json
import logging
import pickle
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import cloudpickle
import numpy as np

from ensemble_launcher.comm import blob
from ensemble_launcher.ensemble import Task, TaskMeta
from ensemble_launcher.ensemble.ensemble import (
    _BY_VALUE_INDEX,
    META_DTYPE,
    build_task,
    decode_deep,
    decode_meta_array,
    encode_deep,
    encode_meta_array,
    meta_row_values,
)
from ensemble_launcher.scheduler.resource import JobResource

logger = logging.getLogger(__name__)

_MSG_REGISTRY: Dict[int, Type["Message"]] = {}

# --------------------------------------------------------------------------- #
#  Wire format                                                                #
# --------------------------------------------------------------------------- #
#
# Every message travels as frames, and nothing in them is pickled except what a class
# lists in ``_OBJECTS`` (rare messages only) and result payloads (decoded only by whoever
# asks for them):
#
#   [header] [record] [column 0] [column 1] ... [object 0] ...
#
# ``header``  "!H16s": type id, message_id (16 zero bytes = none)
# ``record``  the class's scalar fields, packed with its ``_RECORD`` struct (b"" if none);
#             strings are fixed width (STR_BYTES), null padded
# columns     ``_COLUMNS`` attributes as they are (bytes, buffers, arrays; "*_off" ones are
#             int64 offsets)
# objects     ``_OBJECTS``: (field, encode, decode), one frame each
#
# Receiving one only unpacks the two structs and wraps the frames.

_HEADER = struct.Struct("!H16s")
_NO_ID = bytes(16)
STR_BYTES = 32


def _record(fmt: str, *names: str) -> Tuple[struct.Struct, Tuple[str, ...]]:
    return struct.Struct("!" + fmt), names


def _dump(obj) -> bytes:
    return b"" if obj is None else pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def _load(frame):
    return None if len(frame) == 0 else pickle.loads(frame)


def _pack_value(v):
    if isinstance(v, str):
        b = v.encode()
        if len(b) > STR_BYTES:
            logger.warning(f"String field {v!r} truncated to {STR_BYTES} bytes")
        return b
    return v


def _unpack_value(v):
    return v.rstrip(b"\0").decode() if isinstance(v, bytes) else v


@dataclass
class Message:
    """Base of every message. See the wire format above."""

    MSG_TYPE_ID: int = field(default=0, init=False, repr=False)

    message_id: Optional[bytes] = None

    _RECORD = None  # (struct, field names) or None
    _COLUMNS = ()  # attribute names, in frame order
    _OBJECTS = ()  # (field name, encode, decode)

    def to_byte_array(self) -> list:
        frames = [_HEADER.pack(self.MSG_TYPE_ID, self.message_id or _NO_ID)]
        rec = self._RECORD
        frames.append(rec[0].pack(*(_pack_value(getattr(self, n)) for n in rec[1])) if rec else b"")
        for name in self._COLUMNS:
            col = getattr(self, name)
            frames.append(memoryview(col).cast("B") if isinstance(col, np.ndarray) else bytes(col))
        frames.extend(enc(getattr(self, name)) for name, enc, _ in self._OBJECTS)
        return frames

    @classmethod
    def from_byte_array(cls, frames: list) -> "Message":
        type_id, message_id = _HEADER.unpack(frames[0])
        msg_cls = _MSG_REGISTRY.get(type_id)
        if msg_cls is None:
            raise ValueError(f"Unknown message type ID: {type_id}")
        msg = msg_cls.__new__(msg_cls)
        msg.message_id = None if message_id == _NO_ID else message_id
        rec = msg_cls._RECORD
        if rec:
            for name, v in zip(rec[1], rec[0].unpack(frames[1])):
                setattr(msg, name, _unpack_value(v))
        ncols = len(msg_cls._COLUMNS)
        for name, frame in zip(msg_cls._COLUMNS, frames[2 : 2 + ncols]):
            setattr(msg, name, blob.offsets_from_frame(frame) if name.endswith("_off") else frame)
        for (name, _, dec), frame in zip(msg_cls._OBJECTS, frames[2 + ncols :]):
            setattr(msg, name, dec(frame))
        msg._post_decode()
        return msg

    def _post_decode(self) -> None:
        pass

    def to_bytes(self) -> bytes:
        """One buffer: ``!I`` frame count, ``!Q`` per frame length, then the frames."""
        frames = self.to_byte_array()
        lengths = struct.pack(f"!I{len(frames)}Q", len(frames), *(len(f) for f in frames))
        return b"".join([lengths] + frames)

    @classmethod
    def from_bytes(cls, data) -> "Message":
        (nframes,) = struct.unpack_from("!I", data, 0)
        lengths = struct.unpack_from(f"!{nframes}Q", data, 4)
        mv, pos, frames = memoryview(data), 4 + 8 * nframes, []
        for n in lengths:
            frames.append(mv[pos : pos + n])
            pos += n
        return cls.from_byte_array(frames)

    @property
    def nbytes(self) -> int:
        total = 0
        for name in self._COLUMNS:
            col = getattr(self, name)
            total += col.nbytes if isinstance(col, np.ndarray) else len(col)
        return total


@dataclass
class Status(Message):
    MSG_TYPE_ID: int = field(default=1, init=False, repr=False)

    nrunning_tasks: int = 0
    nfailed_tasks: int = 0
    nsuccessful_tasks: int = 0
    nfree_cores: int = 0
    nfree_gpus: Union[int, float] = 0
    nremaining_tasks: int = 0
    ##performance metrics
    task_throughput: float = 0.0
    tag: str = ""

    _RECORD = _record(
        f"qqqqdqd{STR_BYTES}s",
        "nrunning_tasks", "nfailed_tasks", "nsuccessful_tasks", "nfree_cores",
        "nfree_gpus", "nremaining_tasks", "task_throughput", "tag",
    )  # fmt: skip

    def __add__(self, other: Any) -> "Status":
        if not isinstance(other, Status):
            raise TypeError(f"Cannot add Status and {type(other)}")
        return Status(
            nrunning_tasks=self.nrunning_tasks + other.nrunning_tasks,
            nfailed_tasks=self.nfailed_tasks + other.nfailed_tasks,
            nsuccessful_tasks=self.nsuccessful_tasks + other.nsuccessful_tasks,
            nfree_cores=self.nfree_cores + other.nfree_cores,
            nfree_gpus=self.nfree_gpus + other.nfree_gpus,
            nremaining_tasks=self.nremaining_tasks + other.nremaining_tasks,
            task_throughput=self.task_throughput + other.task_throughput,
        )

    __radd__ = __add__

    def to_file(self, fname: str):
        with open(fname, "w") as f:
            json.dump(
                {
                    "nrunning_tasks": self.nrunning_tasks,
                    "nfailed_tasks": self.nfailed_tasks,
                    "nsuccessful_tasks": self.nsuccessful_tasks,
                    "nfree_cores": self.nfree_cores,
                    "nfree_gpus": self.nfree_gpus,
                },
                f,
                indent=2,
            )


@dataclass
class Result:
    """One task's result, as user code sees it. Not a message: results travel in
    `IResultBatch` columns, and `to_results()` builds these."""

    data: Any = None
    task_id: str = None
    success: bool = True
    exception: Optional[str] = None
    uid: Optional[bytes] = None

    def to_dict(self):
        return {
            "data": self.data,
            "task_id": self.task_id,
            "success": self.success,
            "exception": self.exception,
        }


def encode_result_row(r: Result) -> Tuple[bool, bytes]:
    """One result's row as `_ResultColumns` holds it: ``(success, payload)``, the payload being
    ``cloudpickle((task_id, data, exception))``. The uid is not part of it."""
    return r.success, cloudpickle.dumps((r.task_id, r.data, r.exception))


def decode_result_row(success: bool, payload, uid: Optional[bytes] = None) -> Result:
    """The `Result` of an `encode_result_row` row."""
    task_id, data, exception = cloudpickle.loads(payload)
    return Result(uid=uid, task_id=task_id, data=data, success=success, exception=exception)


@dataclass
class _ResultColumns(Message):
    """Results as columns: ``uids`` (16 B each), ``success`` (1 B each), and a payload record
    ``cloudpickle((task_id, data, exception))`` per result.

    Masters route on the two fixed-width columns alone (`rows()`); only the final consumer
    decodes payloads (`to_results()`, or the `data` property kept for user code).
    """

    _COLUMNS = ("_uids", "_success", "_payload", "_payload_off")

    def __post_init__(self):
        self._uids, self._success = b"", b""
        self._payload, self._payload_off = b"", blob.EMPTY_OFFSETS
        self._decoded = None

    def _post_decode(self) -> None:
        self._decoded = None

    @classmethod
    def from_results(cls, results: List[Result], **msg_fields):
        """Encode Result objects (each needs ``uid``; a missing one is sent as zeros)."""
        msg = cls(**msg_fields)
        zero = bytes(blob.UID_BYTES)
        msg._uids = b"".join(r.uid or zero for r in results)
        msg._success = bytes(1 if r.success else 0 for r in results)
        msg._payload, msg._payload_off = blob.encode_column(
            encode_result_row(r)[1] for r in results
        )
        msg._decoded = list(results)
        return msg

    @property
    def nresults(self) -> int:
        return len(self._success)

    def uids(self) -> List[bytes]:
        return blob.split_fixed(self._uids, blob.UID_BYTES)

    def rows(self):
        """``(uid, success)`` per result, read from the fixed-width columns only."""
        return zip(self.uids(), (bool(b) for b in bytes(self._success)))

    def to_results(self) -> List[Result]:
        if self._decoded is None:
            out = []
            for i, (uid, ok) in enumerate(self.rows()):
                out.append(
                    decode_result_row(ok, blob.record(self._payload, self._payload_off, i), uid)
                )
            self._decoded = out
        return self._decoded

    @property
    def data(self) -> List[Result]:
        """Decoded results, for user code (``res.data[i].data``). Masters never touch this."""
        return self.to_results()

    def to_dict(self):
        return {r.task_id: r.to_dict() for r in self.data}

    def select(self, rows, **msg_fields):
        rows = np.asarray(rows, dtype=np.int64)
        msg = type(self)(**msg_fields)
        msg._uids = blob.gather_fixed(self._uids, blob.UID_BYTES, rows)
        msg._success = blob.gather_fixed(self._success, 1, rows)
        msg._payload, msg._payload_off = blob.gather(self._payload, self._payload_off, rows)
        return msg

    @classmethod
    def concat(cls, batches: list, **msg_fields):
        msg = cls(**msg_fields)
        msg._uids = b"".join(bytes(b._uids) for b in batches)
        msg._success = b"".join(bytes(b._success) for b in batches)
        msg._payload, msg._payload_off = blob.concat(
            [(b._payload, b._payload_off) for b in batches]
        )
        return msg


@dataclass
class ResultBatch(_ResultColumns):
    MSG_TYPE_ID: int = field(default=3, init=False, repr=False)


# Results as they travel between nodes. `ResultBatch` (same layout) is what `run()` returns and
# what the parent-dead fallback file holds; it is no longer sent between nodes (see `Done`).
@dataclass
class IResultBatch(_ResultColumns):
    MSG_TYPE_ID: int = field(default=4, init=False, repr=False)


@dataclass
class TaskUpdate(Message):
    """Tasks as columns: ``uids`` (16 B each), a fixed-width metadata record per task (every
    non-deep field, one `ensemble.META_DTYPE` row; read whole columns with `meta_columns`) and
    a deep record per task (executable, args, kwargs, env,
    result). Built with `from_tasks`; masters split and join it with `select` / `concat`
    without decoding; only a worker turns rows back into `Task`s (`task`, `to_tasks`).
    """

    MSG_TYPE_ID: int = field(default=5, init=False, repr=False)

    deleted_uids: List[bytes] = field(default_factory=list)

    _COLUMNS = ("_uids", "_meta", "_deep", "_deep_off")
    _OBJECTS = (("deleted_uids", b"".join, lambda f: blob.split_fixed(f, blob.UID_BYTES)),)

    def __post_init__(self):
        self._uids = b""
        self._meta = np.empty(0, dtype=META_DTYPE)
        self._deep, self._deep_off = b"", blob.EMPTY_OFFSETS

    def meta_columns(self, rows=None) -> np.ndarray:
        """The metadata records (``META_DTYPE``), all or ``rows``; ``meta["nnodes"]`` etc."""
        return self._meta if rows is None else self._meta[rows]

    @classmethod
    def from_tasks(cls, tasks, **msg_fields) -> "TaskUpdate":
        """Encode Task objects. The Tasks themselves are left untouched."""
        tasks = list(tasks)
        msg = cls(**msg_fields)
        msg._uids = b"".join(t.uid for t in tasks)
        msg._meta = encode_meta_array(tasks)
        msg._deep, msg._deep_off = blob.encode_column(encode_deep(t) for t in tasks)
        return msg

    def _post_decode(self):
        self._meta = decode_meta_array(self._meta)

    @property
    def ntasks(self) -> int:
        return len(self._uids) // blob.UID_BYTES

    def uids(self) -> List[bytes]:
        return blob.split_fixed(self._uids, blob.UID_BYTES)

    def uid_at(self, row: int) -> bytes:
        return bytes(memoryview(self._uids)[row * blob.UID_BYTES : (row + 1) * blob.UID_BYTES])

    def meta_values(self, row: int) -> tuple:
        return meta_row_values(self._meta, row)

    def meta(self, row: int) -> TaskMeta:
        return TaskMeta(self.uid_at(row), self.meta_values(row))

    def task(self, row: int) -> Task:
        values = self.meta_values(row)
        by_value = values[_BY_VALUE_INDEX]
        deep = decode_deep(blob.record(self._deep, self._deep_off, row), by_value)
        return build_task(self.uid_at(row), values, deep)

    def to_tasks(self) -> List[Task]:
        return [self.task(i) for i in range(self.ntasks)]

    def select(self, rows, **msg_fields) -> "TaskUpdate":
        rows = np.asarray(rows, dtype=np.int64)
        msg = TaskUpdate(**msg_fields)
        msg._uids = blob.gather_fixed(self._uids, blob.UID_BYTES, rows)
        msg._meta = self._meta[rows]
        msg._deep, msg._deep_off = blob.gather(self._deep, self._deep_off, rows)
        return msg

    @classmethod
    def concat(cls, updates: list, **msg_fields) -> "TaskUpdate":
        msg = cls(**msg_fields)
        msg._uids = b"".join(bytes(u._uids) for u in updates)
        if updates:
            msg._meta = np.concatenate([u._meta for u in updates])
        msg._deep, msg._deep_off = blob.concat([(u._deep, u._deep_off) for u in updates])
        return msg


@dataclass
class NodeUpdate(Message):
    MSG_TYPE_ID: int = field(default=6, init=False, repr=False)

    nodes: Optional[JobResource] = None

    _OBJECTS = (("nodes", _dump, _load),)


@dataclass
class Stop(Message):
    """The parent asks a child to stop: finish, send every result, then Done. (Any other
    stop -- SIGTERM on a non-root node, the parent dying -- just closes the node.)"""

    MSG_TYPE_ID: int = field(default=9, init=False, repr=False)


@dataclass
class TaskRequest(Message):
    MSG_TYPE_ID: int = field(default=10, init=False, repr=False)

    ntasks: int = 0
    free_resources: Optional[JobResource] = None

    _RECORD = _record("q", "ntasks")
    _OBJECTS = (("free_resources", _dump, _load),)


@dataclass
class NodeRequest(Message):
    MSG_TYPE_ID: int = field(default=11, init=False, repr=False)


@dataclass
class Done(Message):
    """A node is finished. ``nresults``: result rows it sent to this parent, so the parent
    can tell results still on the way (no order is guaranteed) from tasks it never got."""

    MSG_TYPE_ID: int = field(default=12, init=False, repr=False)
    nresults: int = 0

    _RECORD = _record("q", "nresults")


all_messages = [
    Message,
    Status,
    ResultBatch,
    TaskUpdate,
    NodeUpdate,
    Stop,
    TaskRequest,
    NodeRequest,
    IResultBatch,
    Done,
]

_MSG_REGISTRY.update(
    {
        next(f.default for f in cls.__dataclass_fields__.values() if f.name == "MSG_TYPE_ID"): cls
        for cls in all_messages
    }
)
