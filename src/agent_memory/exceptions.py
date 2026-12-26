"""Exceptions raised by agent-memory."""

from __future__ import annotations


class AgentMemoryError(Exception):
    """Base class for all agent-memory errors."""


class ScopeError(AgentMemoryError, ValueError):
    """A scope is empty or malformed."""


class RecordNotFoundError(AgentMemoryError, LookupError):
    """No record with that id is visible from the given scope."""


class RevertError(AgentMemoryError):
    """The record cannot be reverted."""
