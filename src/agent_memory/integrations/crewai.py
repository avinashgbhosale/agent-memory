"""A scoped vector storage backend for CrewAI's unified memory."""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ..memory import Memory
from ..types import MemoryRecord, Scope
from . import _require_extra
from ._records import _ScopedRecords

if TYPE_CHECKING:
    from crewai.memory.types import MemoryRecord as CrewRecord
    from crewai.memory.types import ScopeInfo


class CrewAIStorageBackend:
    """Store CrewAI records and embeddings in one exact memory scope.

    Args:
        memory: Memory used to persist CrewAI records.
        scope: Application-selected scope. CrewAI paths are local to this scope.
    """

    def __init__(self, memory: Memory, scope: Scope) -> None:
        self._framework = _require_extra("crewai.memory.types", "crewai")
        self._records = _ScopedRecords(memory, scope, "crewai")

    def save(self, records: list[CrewRecord]) -> None:
        """Insert records or update matching IDs."""
        with self._records.lock:
            for record in records:
                data = record.model_dump(mode="json")
                data["scope"] = _path(record.scope)
                data["embedding"] = record.embedding
                self._records.put(record.id, record.content, data)

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[CrewRecord, float]]:
        """Rank matching records by cosine similarity."""
        query = _unit_vector(query_embedding)
        if query is None:
            return []
        matches: list[tuple[CrewRecord, float]] = []
        for record in self._ordered_records(scope_prefix):
            if not _matches(record, categories, metadata_filter) or record.embedding is None:
                continue
            if len(query) != len(record.embedding):
                continue
            vector = _unit_vector(record.embedding)
            if vector is None:
                continue
            score = max(
                -1.0, min(1.0, math.fsum(a * b for a, b in zip(query, vector, strict=True)))
            )
            if score >= min_score:
                matches.append((record, score))
        matches.sort(key=lambda match: match[1], reverse=True)
        return matches[:limit]

    def delete(
        self,
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        record_ids: list[str] | None = None,
        older_than: datetime | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        """Permanently delete records matching all supplied filters."""
        ids = set(record_ids) if record_ids is not None else None
        cutoff = _utc(older_than) if older_than is not None else None
        with self._records.lock:
            removed = 0
            for stored, record in self._entries(scope_prefix):
                if ids is not None and record.id not in ids:
                    continue
                if cutoff is not None and _utc(record.created_at) >= cutoff:
                    continue
                if _matches(record, categories, metadata_filter):
                    self._records.delete(stored)
                    removed += 1
            return removed

    def update(self, record: CrewRecord) -> None:
        """Replace a record with the same ID."""
        self.save([record])

    def get_record(self, record_id: str) -> CrewRecord | None:
        """Return a record by ID within the configured scope."""
        with self._records.lock:
            stored = self._records.get(record_id)
            return self._decode(stored) if stored is not None else None

    def list_records(
        self, scope_prefix: str | None = None, limit: int = 200, offset: int = 0
    ) -> list[CrewRecord]:
        """Return records in the requested path and its descendants, newest first."""
        return self._ordered_records(scope_prefix)[offset : offset + limit]

    def get_scope_info(self, scope: str) -> ScopeInfo:
        """Summarize a scope's records, categories, dates, and immediate child paths."""
        path = _path(scope)
        records = self._ordered_records(path)
        info: ScopeInfo = self._framework.ScopeInfo(
            path=path,
            record_count=len(records),
            categories=sorted({category for record in records for category in record.categories}),
            oldest_record=records[-1].created_at if records else None,
            newest_record=records[0].created_at if records else None,
            child_scopes=_child_paths(path, records),
        )
        return info

    def list_scopes(self, parent: str = "/") -> list[str]:
        """List immediate child paths below a parent path."""
        return _child_paths(_path(parent), self._ordered_records(parent))

    def list_categories(self, scope_prefix: str | None = None) -> dict[str, int]:
        """Count how many records have each category."""
        records = self._ordered_records(scope_prefix)
        return dict(Counter(category for record in records for category in set(record.categories)))

    def count(self, scope_prefix: str | None = None) -> int:
        """Count records in the requested path and its descendants."""
        with self._records.lock:
            return len(self._entries(scope_prefix))

    def reset(self, scope_prefix: str | None = None) -> None:
        """Permanently delete CrewAI records under the path."""
        self.delete(scope_prefix)

    async def asave(self, records: list[CrewRecord]) -> None:
        """Save records on a worker thread."""
        await asyncio.to_thread(self.save, records)

    async def asearch(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[CrewRecord, float]]:
        """Search records on a worker thread."""
        return await asyncio.to_thread(
            self.search,
            query_embedding,
            scope_prefix,
            categories,
            metadata_filter,
            limit,
            min_score,
        )

    async def adelete(
        self,
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        record_ids: list[str] | None = None,
        older_than: datetime | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        """Delete records on a worker thread."""
        return await asyncio.to_thread(
            self.delete, scope_prefix, categories, record_ids, older_than, metadata_filter
        )

    def _ordered_records(self, scope_prefix: str | None) -> list[CrewRecord]:
        with self._records.lock:
            records = [record for _, record in self._entries(scope_prefix)]
        return sorted(records, key=lambda record: _utc(record.created_at), reverse=True)

    def _entries(self, scope_prefix: str | None) -> list[tuple[MemoryRecord, CrewRecord]]:
        path = _path(scope_prefix or "/")
        return [
            (stored, self._decode(stored))
            for stored in self._records.records()
            if path == "/"
            or stored.data["scope"] == path
            or stored.data["scope"].startswith(path + "/")
        ]

    def _decode(self, stored: MemoryRecord) -> CrewRecord:
        record: CrewRecord = self._framework.MemoryRecord.model_validate(stored.data)
        return record


def _path(scope: str) -> str:
    return "/" + scope.strip("/")


def _child_paths(parent: str, records: list[CrewRecord]) -> list[str]:
    prefix = parent.rstrip("/") + "/"
    return sorted(
        {
            prefix + record.scope[len(prefix) :].split("/", 1)[0]
            for record in records
            if record.scope != parent
        }
    )


def _matches(
    record: CrewRecord, categories: list[str] | None, metadata: dict[str, Any] | None
) -> bool:
    return (not categories or not set(categories).isdisjoint(record.categories)) and all(
        record.metadata.get(key) == value for key, value in (metadata or {}).items()
    )


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def _unit_vector(vector: list[float]) -> list[float] | None:
    norm = math.hypot(*vector)
    return [value / norm for value in vector] if norm and math.isfinite(norm) else None
