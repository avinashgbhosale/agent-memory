"""An asynchronous facade for long-term memory."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from .context import TokenCounter, estimate_tokens
from .embed import EmbedderLike
from .memory import Clock, Memory
from .protocols import Complete, Extractor, MemoryStore, Ranker, Reconciler
from .types import (
    ConsolidationResult,
    Decision,
    MemoryKind,
    MemoryRecord,
    RecallResult,
    RememberResult,
    Scope,
    Trust,
    utcnow,
)


class AsyncMemory:
    """Use `Memory` without blocking the event loop.

    Calls run on worker threads. Custom stores and callbacks must support use
    from those threads.

    Args:
        memory_or_store: A memory to wrap, or a store for a new memory.
            Defaults to a new memory with an in-memory store.
        reconciler: Reconciler for a new memory.
        extractor: Extractor for a new memory.
        ranker: Ranker for a new memory.
        embedder: Embedder for a new memory.
        count_tokens: Token counter for a new memory.
        clock: Clock for a new memory.
    """

    def __init__(
        self,
        memory_or_store: Memory | MemoryStore | None = None,
        *,
        reconciler: Reconciler | None = None,
        extractor: Extractor | None = None,
        ranker: Ranker | None = None,
        embedder: EmbedderLike | None = None,
        count_tokens: TokenCounter = estimate_tokens,
        clock: Clock = utcnow,
    ) -> None:
        self.memory: Memory = (
            memory_or_store
            if isinstance(memory_or_store, Memory)
            else Memory(
                memory_or_store,
                reconciler=reconciler,
                extractor=extractor,
                ranker=ranker,
                embedder=embedder,
                count_tokens=count_tokens,
                clock=clock,
            )
        )

    async def remember(
        self,
        text: str,
        *,
        scope: Scope,
        kind: MemoryKind | str = MemoryKind.SEMANTIC,
        key: str | None = None,
        trust: Trust | str = Trust.USER_STATED,
        data: Mapping[str, Any] | None = None,
        sources: Iterable[str] = (),
        writer: str = "caller",
        valid_from: datetime | None = None,
    ) -> RememberResult:
        """Store a memory."""
        return await asyncio.to_thread(
            self.memory.remember,
            text,
            scope=scope,
            kind=kind,
            key=key,
            trust=trust,
            data=data,
            sources=sources,
            writer=writer,
            valid_from=valid_from,
        )

    async def observe(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        scope: Scope,
        extractor: Extractor | None = None,
        trust: Trust | str | None = None,
        writer: str | None = None,
        sources: Iterable[str] = (),
    ) -> list[RememberResult]:
        """Extract and remember memories from conversation turns."""
        return await asyncio.to_thread(
            self.memory.observe,
            messages,
            scope=scope,
            extractor=extractor,
            trust=trust,
            writer=writer,
            sources=sources,
        )

    async def replace(
        self,
        record_id: str,
        text: str,
        *,
        scope: Scope,
        trust: Trust | str | None = None,
        data: Mapping[str, Any] | None = None,
        sources: Iterable[str] = (),
        writer: str = "caller",
    ) -> RememberResult:
        """Supersede a record with new text."""
        return await asyncio.to_thread(
            self.memory.replace,
            record_id,
            text,
            scope=scope,
            trust=trust,
            data=data,
            sources=sources,
            writer=writer,
        )

    async def consolidate(
        self,
        *,
        scope: Scope,
        kinds: Collection[MemoryKind | str] | None = None,
        similarity_threshold: float = 0.85,
        retire_unused_older_than: timedelta | None = None,
        complete: Complete | None = None,
    ) -> ConsolidationResult:
        """Merge duplicates and optionally retire old, unused records."""
        return await asyncio.to_thread(
            self.memory.consolidate,
            scope=scope,
            kinds=kinds,
            similarity_threshold=similarity_threshold,
            retire_unused_older_than=retire_unused_older_than,
            complete=complete,
        )

    async def recall(
        self,
        query: str = "",
        *,
        scope: Scope,
        limit: int = 10,
        kinds: Collection[MemoryKind | str] | None = None,
        trusts: Collection[Trust | str] | None = None,
        max_tokens: int | None = None,
        as_of: datetime | None = None,
        touch: bool = True,
    ) -> RecallResult:
        """Find memories relevant to the query."""
        return await asyncio.to_thread(
            self.memory.recall,
            query,
            scope=scope,
            limit=limit,
            kinds=kinds,
            trusts=trusts,
            max_tokens=max_tokens,
            as_of=as_of,
            touch=touch,
        )

    async def reindex(
        self, *, scope: Scope, include_invalid: bool = False, batch_size: int = 64
    ) -> int:
        """Rebuild vectors for records in the scope."""
        return await asyncio.to_thread(
            self.memory.reindex, scope=scope, include_invalid=include_invalid, batch_size=batch_size
        )

    async def get(self, record_id: str, *, scope: Scope) -> MemoryRecord:
        """Return one visible record."""
        return await asyncio.to_thread(self.memory.get, record_id, scope=scope)

    async def history(self, record_id: str, *, scope: Scope) -> list[MemoryRecord]:
        """Return all versions of a memory, oldest first."""
        return await asyncio.to_thread(self.memory.history, record_id, scope=scope)

    async def revert(self, record_id: str, *, scope: Scope) -> MemoryRecord:
        """Retire the current record and restore the preceding version."""
        return await asyncio.to_thread(self.memory.revert, record_id, scope=scope)

    async def forget(self, record_id: str, *, scope: Scope, reason: str = "") -> int:
        """Permanently delete a memory and all its versions."""
        return await asyncio.to_thread(self.memory.forget, record_id, scope=scope, reason=reason)

    async def forget_all(self, *, scope: Scope, reason: str = "") -> int:
        """Permanently delete the memories inside a scope."""
        return await asyncio.to_thread(self.memory.forget_all, scope=scope, reason=reason)

    async def decisions(self, *, scope: Scope, record_id: str | None = None) -> list[Decision]:
        """Return visible audit entries, oldest first."""
        return await asyncio.to_thread(self.memory.decisions, scope=scope, record_id=record_id)

    async def close(self) -> None:
        """Close the underlying store."""
        await asyncio.to_thread(self.memory.close)

    async def export(
        self, *, scope: Scope, format: str = "jsonl", include_invalid: bool = True
    ) -> str:
        """Export records visible from the scope."""
        return await asyncio.to_thread(
            self.memory.export, scope=scope, format=format, include_invalid=include_invalid
        )

    async def import_(self, data: str, *, format: str = "jsonl", scope: Scope | None = None) -> int:
        """Import records by ID, optionally replacing their scopes."""
        return await asyncio.to_thread(self.memory.import_, data, format=format, scope=scope)

    async def __aenter__(self) -> AsyncMemory:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
