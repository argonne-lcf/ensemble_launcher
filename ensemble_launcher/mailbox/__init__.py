"""Persistent mailbox in front of a cluster node: the CLI puts tasks (as `TaskUpdate` frames),
a `MailboxBridge` sends them to the cluster and writes results back. Design:
``ideas/04-mailbox.md``."""

from .bridge import MailboxBridge
from .client import MailboxClient
from .registry import create_mailbox_client, create_mailbox_server, mailbox_registry
from .schema import (
    CODE_STATE,
    STATE_CODE,
    TERMINAL,
    TRANSITIONS,
    BatchInfo,
    BatchResults,
    Claim,
    ResultChunk,
    TaskState,
    new_batch_id,
)
from .server import MailboxServer, ServerInfo

__all__ = [
    "CODE_STATE",
    "STATE_CODE",
    "TERMINAL",
    "TRANSITIONS",
    "BatchInfo",
    "BatchResults",
    "Claim",
    "MailboxBridge",
    "MailboxClient",
    "MailboxServer",
    "ResultChunk",
    "ServerInfo",
    "TaskState",
    "create_mailbox_client",
    "create_mailbox_server",
    "mailbox_registry",
    "new_batch_id",
]
