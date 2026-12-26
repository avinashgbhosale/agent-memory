"""Interfaces for stores, embedders, reconcilers and rankers."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from .types import Decision, MemoryKind, MemoryRecord, Scope, ScoredRecord, Trust, Verdict


@runtime_checkable
class MemoryStore(Protocol):
    """Persistence for records and the decision log.

    A store does no reconciliation or ranking; it saves, filters and searches.
    Every read takes the reader's scope and must return only records that
    `scope.can_see(record.scope)` allows.
    """

    def put(self, record: MemoryRecord) -> None:
        """Insert the record, or replace the stored record with the same id."""
        ...

    def get(self, record_id: str) -> MemoryRecord | None:
        """Return the record with that id, or None."""
        ...

    def query(
        self,
        scope: Scope,
        *,
        exact_scope: bool = False,
        kinds: Collection[MemoryKind] | None = None,
        trusts: Collection[Trust] | None = None,
        key: str | None = None,
        fingerprint: str | None = None,
        as_of: datetime | None = None,
        include_invalid: bool = False,
        limit: int | None = None,
    ) -> list[MemoryRecord]:
        """Return matching records, newest first.

        With `exact_scope`, only records stored in exactly `scope` match. `as_of`
        selects records valid at that moment; otherwise only current records
        match unless `include_invalid` is set.
        """
        ...

    def search(
        self,
        scope: Scope,
        text: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        trusts: Collection[Trust] | None = None,
        as_of: datetime | None = None,
        limit: int = 20,
    ) -> list[ScoredRecord]:
        """Return records matching the text by keyword, best first, with positive scores.

        A record matches on the words of its text and of its key.
        """
        ...

    def successors(self, record_id: str) -> list[MemoryRecord]:
        """Return every record whose `supersedes` is `record_id`."""
        ...

    def touch(self, record_ids: Sequence[str], at: datetime) -> None:
        """Record that the records were used: set `last_used_at` and add one to `use_count`."""
        ...

    def delete(self, record_ids: Sequence[str]) -> int:
        """Permanently delete the records and return how many were removed."""
        ...

    def delete_scope(self, scope: Scope) -> list[str]:
        """Permanently delete every record that `scope.contains`, and return their ids."""
        ...

    def append_decision(self, decision: Decision) -> None:
        """Add an entry to the decision log."""
        ...

    def decisions(
        self, scope: Scope, *, record_id: str | None = None, limit: int | None = None
    ) -> list[Decision]:
        """Return log entries visible from `scope`, oldest first, optionally for one record."""
        ...

    def close(self) -> None:
        """Release any resources."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Convert text into vectors in a shared embedding space."""

    def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        """Return one vector per text, in the same order."""
        ...


@runtime_checkable
class VectorSearch(Protocol):
    """Optional store capability for similarity search."""

    def put_vector(self, record_id: str, vector: Sequence[float]) -> None:
        """Attach or replace the vector of an existing record."""
        ...

    def search_vectors(
        self,
        scope: Scope,
        vector: Sequence[float],
        *,
        kinds: Collection[MemoryKind] | None = None,
        trusts: Collection[Trust] | None = None,
        as_of: datetime | None = None,
        limit: int = 20,
    ) -> list[ScoredRecord]:
        """Return positive similarity hits, best first, with the same filters as search."""
        ...


class Reconciler(Protocol):
    """Decides what a new candidate record means for the records already stored."""

    def reconcile(self, candidate: MemoryRecord, existing: Sequence[MemoryRecord]) -> Verdict:
        """Rule on the candidate.

        `existing` holds the current records in the candidate's exact scope and
        kind that share its key or its text fingerprint.
        """
        ...


class Ranker(Protocol):
    """Orders search hits for recall."""

    def rank(self, hits: Sequence[ScoredRecord], now: datetime) -> list[ScoredRecord]:
        """Return the hits re-scored and sorted best first."""
        ...
