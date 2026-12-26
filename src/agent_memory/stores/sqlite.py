"""A store backed by a single SQLite file, with FTS5 keyword search."""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..embed import cosine_similarity
from ..text import tokenize
from ..types import (
    Action,
    Decision,
    MemoryKind,
    MemoryRecord,
    Provenance,
    Scope,
    ScoredRecord,
    Trust,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    kind TEXT NOT NULL,
    trust TEXT NOT NULL,
    key TEXT,
    fingerprint TEXT NOT NULL,
    data TEXT NOT NULL,
    tenant TEXT,
    user TEXT,
    agent TEXT,
    session TEXT,
    writer TEXT NOT NULL,
    sources TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    valid_from INTEGER NOT NULL,
    invalid_at INTEGER,
    supersedes TEXT,
    superseded_by TEXT,
    last_used_at INTEGER,
    use_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS records_scope ON records (tenant, user, agent, session);
CREATE INDEX IF NOT EXISTS records_key ON records (key);
CREATE INDEX IF NOT EXISTS records_fingerprint ON records (fingerprint);
CREATE INDEX IF NOT EXISTS records_supersedes ON records (supersedes);
CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(id UNINDEXED, text, key);
CREATE TABLE IF NOT EXISTS record_vectors (
    id TEXT PRIMARY KEY,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL,
    at INTEGER NOT NULL,
    action TEXT NOT NULL,
    tenant TEXT,
    user TEXT,
    agent TEXT,
    session TEXT,
    record_id TEXT NOT NULL,
    related_id TEXT,
    reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_record ON decisions (record_id);
"""

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_COLUMNS = (
    "id, text, kind, trust, key, fingerprint, data, tenant, user, agent, session, writer, "
    "sources, created_at, valid_from, invalid_at, supersedes, superseded_by, last_used_at, "
    "use_count"
)
_VISIBLE = (
    "tenant IS ? AND user IS ? AND (agent IS NULL OR agent IS ?) "
    "AND (session IS NULL OR session IS ?)"
)
_EXACT = "tenant IS ? AND user IS ? AND agent IS ? AND session IS ?"


class SQLiteStore:
    """Durable single-file store. Safe to share between threads in one process.

    Deleted text is overwritten on disk (`PRAGMA secure_delete`) and removed
    from the search index.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute("PRAGMA secure_delete = ON")
            self._db.executescript(_SCHEMA)

    def put(self, record: MemoryRecord) -> None:
        row = (
            record.id,
            record.text,
            record.kind.value,
            record.trust.value,
            record.key,
            record.fingerprint,
            json.dumps(record.data),
            record.scope.tenant,
            record.scope.user,
            record.scope.agent,
            record.scope.session,
            record.provenance.writer,
            json.dumps(list(record.provenance.sources)),
            _to_ts(record.created_at),
            _to_ts(record.valid_from),
            _to_ts(record.invalid_at),
            record.supersedes,
            record.superseded_by,
            _to_ts(record.last_used_at),
            record.use_count,
        )
        marks = ", ".join("?" * len(row))
        with self._lock, self._db:
            self._db.execute("DELETE FROM records_fts WHERE id = ?", (record.id,))
            self._db.execute(f"INSERT OR REPLACE INTO records ({_COLUMNS}) VALUES ({marks})", row)
            self._db.execute(
                "INSERT INTO records_fts (id, text, key) VALUES (?, ?, ?)",
                (record.id, record.text, record.key or ""),
            )

    def get(self, record_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {_COLUMNS} FROM records WHERE id = ?", (record_id,)
            ).fetchone()
        return _to_record(row) if row else None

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
        where, params = _filters(scope, exact_scope, kinds, trusts, as_of, include_invalid)
        if key is not None:
            where.append("key = ?")
            params.append(key)
        if fingerprint is not None:
            where.append("fingerprint = ?")
            params.append(fingerprint)
        sql = (
            f"SELECT {_COLUMNS} FROM records WHERE {' AND '.join(where)} "
            "ORDER BY created_at DESC, rowid DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [_to_record(row) for row in rows]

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
        terms = sorted(set(tokenize(text)))
        if not terms:
            return []
        match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        where, params = _filters(scope, False, kinds, trusts, as_of, False)
        columns = ", ".join(f"records.{name}" for name in _COLUMNS.split(", "))
        sql = (
            f"SELECT {columns}, bm25(records_fts) AS rank FROM records_fts "
            "JOIN records ON records.id = records_fts.id "
            f"WHERE records_fts MATCH ? AND {' AND '.join(where)} "
            "ORDER BY rank, records.created_at DESC LIMIT ?"
        )
        with self._lock:
            rows = self._db.execute(sql, [match, *params, limit]).fetchall()
        return [ScoredRecord(_to_record(row), max(-float(row["rank"]), 1e-9)) for row in rows]

    def put_vector(self, record_id: str, vector: Sequence[float]) -> None:
        """Attach or replace the vector of an existing record."""
        packed = struct.pack(f"<{len(vector)}d", *vector)
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO record_vectors (id, vector) "
                "SELECT id, ? FROM records WHERE id = ?",
                (packed, record_id),
            )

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
        where, params = _filters(scope, False, kinds, trusts, as_of, False)
        sql = (
            f"SELECT {_COLUMNS}, vector FROM records JOIN record_vectors USING (id) "
            f"WHERE {' AND '.join(where)}"
        )
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        hits = []
        for row in rows:
            packed = row["vector"]
            stored = struct.unpack(f"<{len(packed) // 8}d", packed)
            score = cosine_similarity(vector, stored)
            if score > 0:
                hits.append(ScoredRecord(_to_record(row), score))
        hits.sort(key=lambda hit: (hit.score, hit.record.created_at), reverse=True)
        return hits[:limit]

    def successors(self, record_id: str) -> list[MemoryRecord]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_COLUMNS} FROM records WHERE supersedes = ?", (record_id,)
            ).fetchall()
        return [_to_record(row) for row in rows]

    def touch(self, record_ids: Sequence[str], at: datetime) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "UPDATE records SET last_used_at = ?, use_count = use_count + 1 WHERE id = ?",
                [(_to_ts(at), record_id) for record_id in record_ids],
            )

    def delete(self, record_ids: Sequence[str]) -> int:
        removed = 0
        with self._lock, self._db:
            for record_id in record_ids:
                cursor = self._db.execute("DELETE FROM records WHERE id = ?", (record_id,))
                removed += cursor.rowcount
                self._db.execute("DELETE FROM records_fts WHERE id = ?", (record_id,))
                self._db.execute("DELETE FROM record_vectors WHERE id = ?", (record_id,))
            if removed:
                self._db.execute("INSERT INTO records_fts (records_fts) VALUES ('optimize')")
        return removed

    def delete_scope(self, scope: Scope) -> list[str]:
        where = ["tenant IS ?", "user IS ?"]
        params: list[Any] = [scope.tenant, scope.user]
        if scope.agent is not None:
            where.append("agent = ?")
            params.append(scope.agent)
        if scope.session is not None:
            where.append("session = ?")
            params.append(scope.session)
        with self._lock:
            rows = self._db.execute(
                f"SELECT id FROM records WHERE {' AND '.join(where)}", params
            ).fetchall()
            ids = [row["id"] for row in rows]
            self.delete(ids)
        return ids

    def append_decision(self, decision: Decision) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO decisions (id, at, action, tenant, user, agent, session, record_id, "
                "related_id, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    decision.id,
                    _to_ts(decision.at),
                    decision.action.value,
                    decision.scope.tenant,
                    decision.scope.user,
                    decision.scope.agent,
                    decision.scope.session,
                    decision.record_id,
                    decision.related_id,
                    decision.reason,
                ),
            )

    def decisions(
        self, scope: Scope, *, record_id: str | None = None, limit: int | None = None
    ) -> list[Decision]:
        where = [_VISIBLE]
        params: list[Any] = [scope.tenant, scope.user, scope.agent, scope.session]
        if record_id is not None:
            where.append("(record_id = ? OR related_id = ?)")
            params += [record_id, record_id]
        sql = f"SELECT * FROM decisions WHERE {' AND '.join(where)} ORDER BY seq"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [
            Decision(
                id=row["id"],
                at=_from_ts(row["at"]),
                action=Action(row["action"]),
                scope=Scope(row["tenant"], row["user"], row["agent"], row["session"]),
                record_id=row["record_id"],
                related_id=row["related_id"],
                reason=row["reason"],
            )
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._db.close()


def _filters(
    scope: Scope,
    exact_scope: bool,
    kinds: Collection[MemoryKind] | None,
    trusts: Collection[Trust] | None,
    as_of: datetime | None,
    include_invalid: bool,
) -> tuple[list[str], list[Any]]:
    where = [_EXACT if exact_scope else _VISIBLE]
    params: list[Any] = [scope.tenant, scope.user, scope.agent, scope.session]
    if kinds is not None:
        where.append(f"kind IN ({', '.join('?' * len(kinds))})" if kinds else "0")
        params += [kind.value for kind in kinds]
    if trusts is not None:
        where.append(f"trust IN ({', '.join('?' * len(trusts))})" if trusts else "0")
        params += [trust.value for trust in trusts]
    if as_of is not None:
        where.append("valid_from <= ? AND (invalid_at IS NULL OR invalid_at > ?)")
        params += [_to_ts(as_of), _to_ts(as_of)]
    elif not include_invalid:
        where.append("invalid_at IS NULL")
    return where, params


def _to_ts(moment: datetime | None) -> int | None:
    """Convert to whole microseconds since the epoch, which round-trips exactly."""
    return None if moment is None else (moment - _EPOCH) // timedelta(microseconds=1)


def _from_ts(value: int) -> datetime:
    return _EPOCH + timedelta(microseconds=value)


def _to_record(row: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord(
        id=row["id"],
        text=row["text"],
        scope=Scope(row["tenant"], row["user"], row["agent"], row["session"]),
        kind=MemoryKind(row["kind"]),
        trust=Trust(row["trust"]),
        key=row["key"],
        data=json.loads(row["data"]),
        provenance=Provenance(writer=row["writer"], sources=tuple(json.loads(row["sources"]))),
        created_at=_from_ts(row["created_at"]),
        valid_from=_from_ts(row["valid_from"]),
        invalid_at=None if row["invalid_at"] is None else _from_ts(row["invalid_at"]),
        supersedes=row["supersedes"],
        superseded_by=row["superseded_by"],
        last_used_at=None if row["last_used_at"] is None else _from_ts(row["last_used_at"]),
        use_count=row["use_count"],
    )
