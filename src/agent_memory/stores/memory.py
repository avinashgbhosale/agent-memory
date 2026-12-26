"""A store that keeps everything in process memory."""

from __future__ import annotations

import math
import threading
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace
from datetime import datetime

from ..embed import cosine_similarity
from ..text import searchable, tokenize
from ..types import Decision, MemoryKind, MemoryRecord, Scope, ScoredRecord, Trust

_K1 = 1.2
_B = 0.75


class InMemoryStore:
    """Thread-safe store for tests, scripts and short-lived agents. Nothing is persisted."""

    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._decisions: list[Decision] = []
        self._lock = threading.RLock()

    def put(self, record: MemoryRecord) -> None:
        with self._lock:
            self._records[record.id] = record

    def get(self, record_id: str) -> MemoryRecord | None:
        with self._lock:
            return self._records.get(record_id)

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
        with self._lock:
            records = list(self._records.values())
        matches = [
            record
            for record in records
            if (record.scope == scope if exact_scope else scope.can_see(record.scope))
            and (kinds is None or record.kind in kinds)
            and (trusts is None or record.trust in trusts)
            and (key is None or record.key == key)
            and (fingerprint is None or record.fingerprint == fingerprint)
            and _in_time(record, as_of, include_invalid)
        ]
        matches.sort(key=lambda record: record.created_at, reverse=True)
        return matches if limit is None else matches[:limit]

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
        terms = set(tokenize(text))
        if not terms:
            return []
        candidates = self.query(scope, kinds=kinds, trusts=trusts, as_of=as_of)
        if not candidates:
            return []
        docs = [Counter(tokenize(searchable(r.text, r.key))) for r in candidates]
        average = sum(sum(doc.values()) for doc in docs) / len(docs) or 1.0
        total = len(docs)
        idf = {}
        for term in terms:
            containing = sum(1 for doc in docs if term in doc)
            idf[term] = math.log(1.0 + (total - containing + 0.5) / (containing + 0.5))
        hits = []
        for record, doc in zip(candidates, docs, strict=True):
            length = sum(doc.values())
            score = 0.0
            for term in terms:
                frequency = doc.get(term, 0)
                if frequency:
                    norm = frequency + _K1 * (1.0 - _B + _B * length / average)
                    score += idf[term] * frequency * (_K1 + 1.0) / norm
            if score > 0:
                hits.append(ScoredRecord(record, score))
        hits.sort(key=lambda hit: (hit.score, hit.record.created_at), reverse=True)
        return hits[:limit]

    def put_vector(self, record_id: str, vector: Sequence[float]) -> None:
        """Attach or replace the vector of an existing record."""
        with self._lock:
            if record_id in self._records:
                self._vectors[record_id] = tuple(vector)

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
        """Return records with positive cosine similarity, best first."""
        with self._lock:
            candidates = [
                (record, self._vectors[record.id])
                for record in self.query(scope, kinds=kinds, trusts=trusts, as_of=as_of)
                if record.id in self._vectors
            ]
        hits = []
        for record, stored in candidates:
            score = cosine_similarity(vector, stored)
            if score > 0:
                hits.append(ScoredRecord(record, score))
        hits.sort(key=lambda hit: (hit.score, hit.record.created_at), reverse=True)
        return hits[:limit]

    def successors(self, record_id: str) -> list[MemoryRecord]:
        with self._lock:
            return [record for record in self._records.values() if record.supersedes == record_id]

    def touch(self, record_ids: Sequence[str], at: datetime) -> None:
        with self._lock:
            for record_id in record_ids:
                record = self._records.get(record_id)
                if record is not None:
                    self._records[record_id] = replace(
                        record, last_used_at=at, use_count=record.use_count + 1
                    )

    def delete(self, record_ids: Sequence[str]) -> int:
        with self._lock:
            for record_id in record_ids:
                self._vectors.pop(record_id, None)
            return sum(1 for record_id in record_ids if self._records.pop(record_id, None))

    def delete_scope(self, scope: Scope) -> list[str]:
        with self._lock:
            doomed = [r.id for r in self._records.values() if scope.contains(r.scope)]
            self.delete(doomed)
            return doomed

    def append_decision(self, decision: Decision) -> None:
        with self._lock:
            self._decisions.append(decision)

    def decisions(
        self, scope: Scope, *, record_id: str | None = None, limit: int | None = None
    ) -> list[Decision]:
        with self._lock:
            entries = [
                decision
                for decision in self._decisions
                if scope.can_see(decision.scope)
                and (record_id is None or record_id in (decision.record_id, decision.related_id))
            ]
        return entries if limit is None else entries[:limit]

    def close(self) -> None:
        return None


def _in_time(record: MemoryRecord, as_of: datetime | None, include_invalid: bool) -> bool:
    if as_of is not None:
        return record.valid_at(as_of)
    return include_invalid or record.is_current
