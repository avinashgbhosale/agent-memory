"""The `Memory` facade: remember, recall, forget, history and revert."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from .context import TokenCounter, build_context, estimate_tokens
from .embed import EmbedderLike, embed_texts
from .exceptions import RecordNotFoundError, RevertError
from .io import export_records, import_records
from .protocols import MemoryStore, Ranker, Reconciler, VectorSearch
from .rank import RecencyRanker, ReciprocalRankFusion
from .reconcile import KeyedReconciler
from .stores.memory import InMemoryStore
from .text import searchable
from .types import (
    Action,
    Decision,
    MemoryKind,
    MemoryRecord,
    Provenance,
    RecallResult,
    RememberResult,
    Scope,
    ScoredRecord,
    Trust,
    utcnow,
)

Clock = Callable[[], datetime]


class Memory:
    """Long-term memory for an agent.

    Example:
        ```python
        from agent_memory import Memory, Scope

        memory = Memory()
        scope = Scope(user="alice")
        memory.remember("Prefers pnpm over npm", scope=scope, key="pref.package_manager")
        print(memory.recall("which package manager?", scope=scope).context)
        ```

    Args:
        store: Where records are kept. Defaults to an `InMemoryStore`.
        reconciler: Decides whether a write adds, supersedes or is a duplicate.
        ranker: Orders search hits for recall.
        embedder: Optional text embedder for vector-capable stores.
        count_tokens: Token counter used for the recall budget.
        clock: Source of the current time; must return timezone-aware datetimes.
    """

    def __init__(
        self,
        store: MemoryStore | None = None,
        *,
        reconciler: Reconciler | None = None,
        ranker: Ranker | None = None,
        embedder: EmbedderLike | None = None,
        count_tokens: TokenCounter = estimate_tokens,
        clock: Clock = utcnow,
    ) -> None:
        self.store: MemoryStore = store if store is not None else InMemoryStore()
        self.reconciler: Reconciler = reconciler if reconciler is not None else KeyedReconciler()
        default_ranker: Ranker = (
            ReciprocalRankFusion()
            if embedder is not None and isinstance(self.store, VectorSearch)
            else RecencyRanker()
        )
        self.ranker: Ranker = ranker if ranker is not None else default_ranker
        self.embedder = embedder
        self.count_tokens = count_tokens
        self._clock = clock

    def remember(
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
        """Store a memory.

        The reconciler compares it with current records in the same scope and
        kind. With the default reconciler, identical text is a no-op and a
        record with the same `key` is superseded.

        Args:
            text: The memory itself.
            scope: Who the memory belongs to.
            kind: `semantic`, `episodic` or `procedural`.
            key: Stable name for the fact; a later write with the same key replaces it.
            trust: Where the memory came from.
            data: Optional JSON-serializable payload.
            sources: Ids of the messages or documents it was taken from.
            writer: Who is writing it.
            valid_from: When the fact became true. Defaults to now.

        Returns:
            What happened, and the record that now holds the memory.
        """
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        now = self._now()
        candidate = MemoryRecord(
            id=uuid.uuid4().hex,
            text=text.strip(),
            scope=scope,
            kind=MemoryKind(kind),
            trust=Trust(trust),
            key=key,
            data=dict(data or {}),
            provenance=Provenance(writer=writer, sources=tuple(sources)),
            created_at=now,
            valid_from=_aware(valid_from) if valid_from is not None else now,
        )
        existing = self._existing(candidate)
        verdict = self.reconciler.reconcile(candidate, existing)
        target = next((r for r in existing if r.id == verdict.target_id), None)

        if verdict.action is Action.NOOP and target is not None:
            self._log(Action.NOOP, scope, target.id, None, verdict.reason)
            return RememberResult(Action.NOOP, target)
        if verdict.action is Action.SUPERSEDE and target is not None:
            return self._supersede(target, candidate, verdict.reason)
        vector = self._embed_record(candidate)
        self._put_record(candidate, vector)
        self._log(Action.ADD, scope, candidate.id, None, verdict.reason)
        return RememberResult(Action.ADD, candidate)

    def replace(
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
        """Supersede a specific record with new text, keeping its kind, key and scope.

        Raises:
            RecordNotFoundError: If the record is not visible from `scope`.
            ValueError: If the record is not current.
        """
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        old = self.get(record_id, scope=scope)
        if not old.is_current:
            raise ValueError("only a current record can be replaced")
        now = self._now()
        new = MemoryRecord(
            id=uuid.uuid4().hex,
            text=text.strip(),
            scope=old.scope,
            kind=old.kind,
            trust=Trust(trust) if trust is not None else old.trust,
            key=old.key,
            data=dict(data) if data is not None else dict(old.data),
            provenance=Provenance(writer=writer, sources=tuple(sources)),
            created_at=now,
            valid_from=now,
        )
        return self._supersede(old, new, "replaced by id")

    def recall(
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
        """Find memories relevant to the query.

        Args:
            query: What to look for. An empty query returns the most recent memories.
            scope: The reader. Only records visible from this scope are returned.
            limit: Maximum number of records.
            kinds: Restrict to these kinds.
            trusts: Restrict to these trust levels.
            max_tokens: Budget for `context`; records that do not fit are left out of it.
            as_of: Recall what was valid at this moment instead of what is current.
            touch: Whether to record the returned records as used.

        Returns:
            The records, best first, and a prompt-ready `context` block.
        """
        if limit <= 0:
            raise ValueError("limit must be positive")
        now = self._now()
        kind_set = None if kinds is None else {MemoryKind(kind) for kind in kinds}
        trust_set = None if trusts is None else {Trust(trust) for trust in trusts}
        moment = _aware(as_of) if as_of is not None else None

        hits: list[ScoredRecord]
        if query.strip():
            candidate_limit = max(limit * 5, 50)
            hits = self.store.search(
                scope,
                query,
                kinds=kind_set,
                trusts=trust_set,
                as_of=moment,
                limit=candidate_limit,
            )
            if self.embedder is not None and isinstance(self.store, VectorSearch):
                vector = embed_texts(self.embedder, [query])[0]
                vectors = self.store.search_vectors(
                    scope,
                    vector,
                    kinds=kind_set,
                    trusts=trust_set,
                    as_of=moment,
                    limit=candidate_limit,
                )
                if isinstance(self.ranker, ReciprocalRankFusion):
                    hits = self.ranker.fuse(hits, vectors, now)
                else:
                    hits = self.ranker.rank(ReciprocalRankFusion().fuse(hits, vectors, now), now)
            else:
                hits = self.ranker.rank(hits, now)
            hits = hits[:limit]
        else:
            recent = self.store.query(
                scope, kinds=kind_set, trusts=trust_set, as_of=moment, limit=limit
            )
            hits = [ScoredRecord(record, 0.0) for record in recent]

        context, included = build_context(
            hits, max_tokens=max_tokens, count_tokens=self.count_tokens
        )
        if touch and hits:
            self.store.touch([hit.record.id for hit in hits], now)
        return RecallResult(tuple(hits), context, truncated=included < len(hits))

    def reindex(self, *, scope: Scope, include_invalid: bool = False, batch_size: int = 64) -> int:
        """Rebuild vectors for records stored in exactly this scope, returning their count.

        Set `include_invalid` to also index past versions for point-in-time recall.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.embedder is None or not isinstance(self.store, VectorSearch):
            raise ValueError("reindex requires an embedder and a vector-capable store")
        records = self.store.query(scope, exact_scope=True, include_invalid=include_invalid)
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            vectors = embed_texts(self.embedder, [searchable(r.text, r.key) for r in batch])
            for record, vector in zip(batch, vectors, strict=True):
                self.store.put_vector(record.id, vector)
        return len(records)

    def get(self, record_id: str, *, scope: Scope) -> MemoryRecord:
        """Return one record.

        Raises:
            RecordNotFoundError: If it does not exist or is not visible from `scope`.
        """
        record = self.store.get(record_id)
        if record is None or not scope.can_see(record.scope):
            raise RecordNotFoundError(record_id)
        return record

    def history(self, record_id: str, *, scope: Scope) -> list[MemoryRecord]:
        """Return every version of a memory, oldest first.

        Includes the versions before and after `record_id`, and any that were reverted.
        """
        root = self.get(record_id, scope=scope)
        while root.supersedes is not None:
            parent = self.store.get(root.supersedes)
            if parent is None:
                break
            root = parent
        chain: list[MemoryRecord] = []
        pending = [root]
        seen: set[str] = set()
        while pending:
            record = pending.pop()
            if record.id in seen:
                continue
            seen.add(record.id)
            chain.append(record)
            pending.extend(self.store.successors(record.id))
        chain.sort(key=lambda record: record.created_at)
        return chain

    def revert(self, record_id: str, *, scope: Scope) -> MemoryRecord:
        """Undo a supersession: retire the record and make its predecessor current again.

        The reverted record is kept in the history, marked invalid.

        Returns:
            The restored predecessor.

        Raises:
            RecordNotFoundError: If the record is not visible from `scope`.
            RevertError: If the record is not current, or superseded nothing.
        """
        record = self.get(record_id, scope=scope)
        if not record.is_current:
            raise RevertError("only the current version of a memory can be reverted")
        if record.supersedes is None:
            raise RevertError("this record did not supersede anything; use forget() to remove it")
        previous = self.store.get(record.supersedes)
        if previous is None:
            raise RevertError("the superseded record no longer exists")
        now = self._now()
        restored = replace(previous, invalid_at=None, superseded_by=None)
        self.store.put(replace(record, invalid_at=now))
        self.store.put(restored)
        self._log(Action.REVERT, record.scope, record.id, restored.id, "reverted by caller")
        return restored

    def forget(self, record_id: str, *, scope: Scope, reason: str = "") -> int:
        """Permanently delete a memory and all of its earlier and later versions.

        Returns:
            The number of records deleted.

        Raises:
            RecordNotFoundError: If the record is not visible from `scope`.
        """
        chain = self.history(record_id, scope=scope)
        removed = self.store.delete([record.id for record in chain])
        for record in chain:
            self._log(Action.FORGET, record.scope, record.id, None, reason)
        return removed

    def forget_all(self, *, scope: Scope, reason: str = "") -> int:
        """Permanently delete every memory inside a scope.

        Tenant and user must match exactly. If `scope` names an agent or
        session, only memories stored for that agent or session are deleted;
        otherwise all of the user's memories are.

        Returns:
            The number of records deleted.
        """
        removed = self.store.delete_scope(scope)
        for record_id in removed:
            self._log(Action.FORGET, scope, record_id, None, reason)
        return len(removed)

    def decisions(self, *, scope: Scope, record_id: str | None = None) -> list[Decision]:
        """Return the audit log visible from `scope`, oldest first."""
        return self.store.decisions(scope, record_id=record_id)

    def close(self) -> None:
        """Close the underlying store."""
        self.store.close()

    def export(self, *, scope: Scope, format: str = "jsonl", include_invalid: bool = True) -> str:
        """Export records visible from scope as native JSONL, MIF or UMP."""
        return export_records(self, scope=scope, format=format, include_invalid=include_invalid)

    def import_(self, data: str, *, format: str = "jsonl", scope: Scope | None = None) -> int:
        """Import records by ID, optionally replacing their scopes."""
        return import_records(self, data, format=format, scope=scope)

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _existing(self, candidate: MemoryRecord) -> list[MemoryRecord]:
        found: dict[str, MemoryRecord] = {}
        kinds = [candidate.kind]
        if candidate.key is not None:
            for record in self.store.query(
                candidate.scope, exact_scope=True, kinds=kinds, key=candidate.key
            ):
                found[record.id] = record
        for record in self.store.query(
            candidate.scope, exact_scope=True, kinds=kinds, fingerprint=candidate.fingerprint
        ):
            found.setdefault(record.id, record)
        return list(found.values())

    def _supersede(self, old: MemoryRecord, new: MemoryRecord, reason: str) -> RememberResult:
        new = replace(new, supersedes=old.id)
        vector = self._embed_record(new)
        retired = replace(old, invalid_at=new.valid_from, superseded_by=new.id)
        self.store.put(retired)
        self._put_record(new, vector)
        self._log(Action.SUPERSEDE, new.scope, new.id, old.id, reason)
        return RememberResult(Action.SUPERSEDE, new, retired)

    def _embed_record(self, record: MemoryRecord) -> Sequence[float] | None:
        if self.embedder is None or not isinstance(self.store, VectorSearch):
            return None
        return embed_texts(self.embedder, [searchable(record.text, record.key)])[0]

    def _put_record(self, record: MemoryRecord, vector: Sequence[float] | None) -> None:
        self.store.put(record)
        if vector is not None and isinstance(self.store, VectorSearch):
            self.store.put_vector(record.id, vector)

    def _log(
        self, action: Action, scope: Scope, record_id: str, related_id: str | None, reason: str
    ) -> None:
        self.store.append_decision(
            Decision(
                id=uuid.uuid4().hex,
                at=self._now(),
                action=action,
                scope=scope,
                record_id=record_id,
                related_id=related_id,
                reason=reason,
            )
        )

    def _now(self) -> datetime:
        return _aware(self._clock())


def _aware(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError("datetimes must be timezone-aware")
    return moment.astimezone(timezone.utc)
