"""Persistent mailbox in front of `ClusterClient`: the CLI puts tasks, a `MailboxBridge` runs
them on the cluster and writes results back. Design: ``ideas/04-mailbox.md``."""

from .bridge import MailboxBridge
from .client import MailboxClient
from .registry import create_mailbox_client, create_mailbox_server, mailbox_registry
from .schema import (
    TERMINAL,
    Claim,
    MailboxRecord,
    Outcome,
    TaskState,
    new_task_id,
)
from .server import MailboxServer, ServerInfo

__all__ = [
    "TERMINAL",
    "Claim",
    "MailboxBridge",
    "MailboxClient",
    "MailboxRecord",
    "MailboxServer",
    "Outcome",
    "ServerInfo",
    "TaskState",
    "create_mailbox_client",
    "create_mailbox_server",
    "mailbox_registry",
    "new_task_id",
]
