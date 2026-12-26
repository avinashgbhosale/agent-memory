"""Core data types: scopes, records, decisions and recall results."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from .exceptions import ScopeError

_WHITESPACE = re.compile(r"\s+")


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def normalize_text(text: str) -> str:
    """Lower-case and collapse whitespace so trivially different texts compare equal."""
    return _WHITESPACE.sub(" ", text).strip().casefold()


def fingerprint(text: str) -> str:
    """Return a stable hash of the normalized text, used to detect duplicates."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


class MemoryKind(str, Enum):
    """What sort of memory a record holds."""

    SEMANTIC = "semantic"
    """A durable fact, such as a user preference."""
    EPISODIC = "episodic"
    """Something that happened at a point in time."""
    PROCEDURAL = "procedural"
    """How to do something: a rule, instruction or learned procedure."""


class Trust(str, Enum):
    """Where a memory came from, and so how far it should be trusted."""

    USER_STATED = "user_stated"
    """The user said it directly."""
    AGENT_INFERRED = "agent_inferred"
    """The agent or an extractor concluded it."""
    TOOL_OUTPUT = "tool_output"
    """It came from a tool result."""
    EXTERNAL = "external"
    """It came from content outside the conversation, such as a web page or file."""


class Action(str, Enum):
    """What a write or maintenance operation did to the store."""

    ADD = "add"
    SUPERSEDE = "supersede"
    NOOP = "noop"
    FORGET = "forget"
    REVERT = "revert"
    RETIRE = "retire"


@dataclass(frozen=True)
class Scope:
    """Who a memory belongs to.

    At least one field must be set. `tenant` and `user` isolate memories: a read
    only ever sees records whose tenant and user equal its own. `agent` and
    `session` narrow memories: a record with no agent (or session) is visible to
    every agent (or session) of that user, while a record that names one is
    visible only there.
    """

    tenant: str | None = None
    user: str | None = None
    agent: str | None = None
    session: str | None = None

    def __post_init__(self) -> None:
        values = (self.tenant, self.user, self.agent, self.session)
        for value in values:
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ScopeError("scope fields must be non-empty strings or None")
        if all(value is None for value in values):
            raise ScopeError("a scope needs at least one of tenant, user, agent or session")

    def can_see(self, other: Scope) -> bool:
        """Return whether a reader in this scope may see a record stored in `other`."""
        return (
            self.tenant == other.tenant
            and self.user == other.user
            and other.agent in (None, self.agent)
            and other.session in (None, self.session)
        )

    def contains(self, other: Scope) -> bool:
        """Return whether `other` lies inside this scope.

        Fields left unset here match anything, except that tenant and user must
        always be equal. Used when forgetting everything in a scope.
        """
        return (
            self.tenant == other.tenant
            and self.user == other.user
            and self.agent in (None, other.agent)
            and self.session in (None, other.session)
        )


@dataclass(frozen=True)
class Provenance:
    """Where a record came from."""

    writer: str = "caller"
    """Who wrote the record: for example `caller`, `agent` or an extractor name."""
    sources: tuple[str, ...] = ()
    """Ids of the messages, tool calls or documents the memory was taken from."""


@dataclass(frozen=True)
class CandidateMemory:
    """A fact extracted from conversation turns, before it is stored."""

    text: str
    kind: MemoryKind = MemoryKind.SEMANTIC
    key: str | None = None
    trust: Trust = Trust.AGENT_INFERRED
    data: dict[str, Any] = field(default_factory=dict)
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryRecord:
    """One stored memory.

    Records are never edited in place. A changed fact is written as a new record
    that supersedes the old one; the old record is kept with `invalid_at` set.
    """

    id: str
    text: str
    scope: Scope
    kind: MemoryKind = MemoryKind.SEMANTIC
    trust: Trust = Trust.USER_STATED
    key: str | None = None
    """Optional stable name for the fact, such as `preference.package_manager`.

    Writing a record with the same key, kind and scope supersedes the current one.
    """
    data: dict[str, Any] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)
    created_at: datetime = field(default_factory=utcnow)
    valid_from: datetime = field(default_factory=utcnow)
    invalid_at: datetime | None = None
    supersedes: str | None = None
    superseded_by: str | None = None
    last_used_at: datetime | None = None
    use_count: int = 0

    @property
    def fingerprint(self) -> str:
        """Hash of the normalized text."""
        return fingerprint(self.text)

    @property
    def is_current(self) -> bool:
        """Whether the record has not been superseded or reverted."""
        return self.invalid_at is None

    def valid_at(self, moment: datetime) -> bool:
        """Return whether the record was valid at `moment`."""
        return self.valid_from <= moment and (self.invalid_at is None or moment < self.invalid_at)


@dataclass(frozen=True)
class Decision:
    """An audit log entry: what happened to which record, and why.

    Decisions store ids, not the records themselves. Keep memory text out of
    custom reasons, which remain in the log after a forget.
    """

    id: str
    at: datetime
    action: Action
    scope: Scope
    record_id: str
    related_id: str | None = None
    """The other record involved: the one superseded, restored or duplicated."""
    reason: str = ""


@dataclass(frozen=True)
class Verdict:
    """A reconciler's ruling on a candidate record."""

    action: Action
    target_id: str | None = None
    """The existing record to supersede, or the duplicate that makes this a no-op."""
    reason: str = ""


@dataclass(frozen=True)
class RememberResult:
    """The outcome of a write."""

    action: Action
    record: MemoryRecord
    """The record that now holds the memory: new for add and supersede, existing for no-op."""
    previous: MemoryRecord | None = None
    """The record that was superseded, if any."""


@dataclass(frozen=True)
class ConsolidationResult:
    """New merged records and records retired for disuse."""

    merged: tuple[RememberResult, ...] = ()
    retired: tuple[MemoryRecord, ...] = ()


@dataclass(frozen=True)
class ScoredRecord:
    """A record with its relevance score, higher is better."""

    record: MemoryRecord
    score: float


@dataclass(frozen=True)
class RecallResult:
    """Records returned by a recall, plus a prompt-ready block of them."""

    items: tuple[ScoredRecord, ...]
    context: str
    """Text to place in a prompt. Empty when nothing was recalled."""
    truncated: bool = False
    """Whether some recalled records were left out of `context` to fit the budget."""

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        """The recalled records, best first."""
        return tuple(item.record for item in self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return bool(self.items)
