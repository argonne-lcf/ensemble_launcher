"""Mailbox clients: how a process talks to the mailbox. One module per backend."""

from .base import MailboxClient

__all__ = ["MailboxClient"]
