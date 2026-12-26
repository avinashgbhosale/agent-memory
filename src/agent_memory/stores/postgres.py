"""Postgres storage with indexed full-text search."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from importlib import import_module
from threading import Lock
from typing import Any, cast

from ..text import searchable, tokenize
from ..types import Decision, MemoryKind, MemoryRecord, Scope, ScoredRecord, Trust, utcnow
from ._server import decision_fields, record_fields, scope_parts, to_decision, to_record, to_ts

_ISOLATION = "tenant IS NOT DISTINCT FROM %s AND user_id IS NOT DISTINCT FROM %s"
_VISIBLE = _ISOLATION + " AND (agent IS NULL OR agent = %s) AND (session IS NULL OR session = %s)"
_EXACT = _ISOLATION + " AND agent IS NOT DISTINCT FROM %s AND session IS NOT DISTINCT FROM %s"


class PostgresStore:
    """Thread-safe Postgres store backed by a psycopg connection pool.

    The first operation creates the schema and tables if needed. Use a dedicated
    schema (default: `agent_memory`) or provision it before first use.
    """

    def __init__(
        self,
        conninfo: str,
        *,
        schema: str = "agent_memory",
        min_size: int = 1,
        max_size: int = 10,
    ) -> None:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]{0,62}", schema):
            raise ValueError("schema must be a Postgres identifier of up to 63 ASCII characters")
        try:
            rows = import_module("psycopg.rows")
            pool = import_module("psycopg_pool")
        except ImportError as exc:
            raise ImportError(
                'PostgresStore requires pip install "agent-memory[postgres]"'
            ) from exc
        self._pool = pool.ConnectionPool(
            conninfo,
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": rows.dict_row},
            open=False,
        )
        self._schema = f'"{schema}"'
        self._records = f"{self._schema}.records"
        self._decisions = f"{self._schema}.decisions"
        self._lock = Lock()
        self._ready = False

    def _initialize(self) -> None:
        version = f"{self._schema}.schema_version"
        with self._pool.connection() as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))", (f"agent-memory:{self._schema}",)
            )
            if (
                conn.execute("SELECT to_regnamespace(%s)", (self._schema,)).fetchone()[
                    "to_regnamespace"
                ]
                is None
            ):
                conn.execute(f"CREATE SCHEMA {self._schema}")
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {version} (
                    version INTEGER PRIMARY KEY,
                    applied_at BIGINT NOT NULL
                )
                """)
            row = conn.execute(f"SELECT max(version) AS version FROM {version}").fetchone()
            if row["version"] == 1:
                return
            if row["version"] is not None:
                raise RuntimeError(f"Unsupported PostgresStore schema version: {row['version']}")
            conn.execute(f"""
                CREATE TABLE {self._records} (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    trust TEXT NOT NULL,
                    key TEXT,
                    fingerprint TEXT NOT NULL,
                    data TEXT NOT NULL,
                    tenant TEXT COLLATE "C",
                    user_id TEXT COLLATE "C",
                    agent TEXT COLLATE "C",
                    session TEXT COLLATE "C",
                    writer TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    created_at BIGINT NOT NULL,
                    valid_from BIGINT NOT NULL,
                    invalid_at BIGINT,
                    supersedes TEXT,
                    superseded_by TEXT,
                    last_used_at BIGINT,
                    use_count BIGINT NOT NULL,
                    search_vector TSVECTOR NOT NULL
                );
                CREATE INDEX records_scope ON {self._records} (tenant, user_id, agent, session);
                CREATE INDEX records_key ON {self._records} (key);
                CREATE INDEX records_fingerprint ON {self._records} (fingerprint);
                CREATE INDEX records_supersedes ON {self._records} (supersedes);
                CREATE INDEX records_search ON {self._records} USING GIN (search_vector);
                CREATE TABLE {self._decisions} (
                    seq BIGSERIAL PRIMARY KEY,
                    id TEXT NOT NULL,
                    at BIGINT NOT NULL,
                    action TEXT NOT NULL,
                    tenant TEXT COLLATE "C",
                    user_id TEXT COLLATE "C",
                    agent TEXT COLLATE "C",
                    session TEXT COLLATE "C",
                    record_id TEXT NOT NULL,
                    related_id TEXT,
                    reason TEXT NOT NULL
                );
                CREATE INDEX decisions_scope ON {self._decisions} (tenant, user_id, agent, session);
                """)
            conn.execute(f"INSERT INTO {version} VALUES (1, %s)", (to_ts(utcnow()),))

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        with self._lock:
            if not self._ready:
                self._pool.open()
                self._initialize()
                self._ready = True
        with self._pool.connection() as conn:
            yield conn

    def _rows(self, sql: str, params: Sequence[Any]) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return cast("list[dict[str, Any]]", conn.execute(sql, params).fetchall())

    def put(self, record: MemoryRecord) -> None:
        fields = record_fields(record)
        columns = ", ".join(fields)
        marks = ", ".join(["%s"] * len(fields))
        updates = ", ".join(f"{name} = EXCLUDED.{name}" for name in fields if name != "id")
        words = " ".join(tokenize(searchable(record.text, record.key)))
        with self._connection() as conn:
            conn.execute(
                f"INSERT INTO {self._records} ({columns}, search_vector) "
                f"VALUES ({marks}, to_tsvector('pg_catalog.simple', %s)) ON CONFLICT (id) "
                f"DO UPDATE SET {updates}, search_vector = EXCLUDED.search_vector",
                (*fields.values(), words),
            )

    def get(self, record_id: str) -> MemoryRecord | None:
        rows = self._rows(f"SELECT * FROM {self._records} WHERE id = %s", (record_id,))
        return to_record(rows[0]) if rows else None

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
            where.append("key = %s")
            params.append(key)
        if fingerprint is not None:
            where.append("fingerprint = %s")
            params.append(fingerprint)
        sql = f"SELECT * FROM {self._records} WHERE {' AND '.join(where)} ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(limit)
        return [to_record(row) for row in self._rows(sql, params)]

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
        if not terms or limit == 0:
            return []
        match = " || ".join(["plainto_tsquery('pg_catalog.simple', %s)"] * len(terms))
        where, params = _filters(scope, False, kinds, trusts, as_of, False)
        sql = (
            f"SELECT r.*, ts_rank(search_vector, terms.query) AS score FROM {self._records} r "
            f"CROSS JOIN (SELECT {match} AS query) terms "
            f"WHERE search_vector @@ terms.query AND {' AND '.join(where)} "
            "ORDER BY score DESC, created_at DESC LIMIT %s"
        )
        return [
            ScoredRecord(to_record(row), max(float(row["score"]), 1e-9))
            for row in self._rows(sql, [*terms, *params, limit])
        ]

    def successors(self, record_id: str) -> list[MemoryRecord]:
        return [
            to_record(row)
            for row in self._rows(
                f"SELECT * FROM {self._records} WHERE supersedes = %s", (record_id,)
            )
        ]

    def touch(self, record_ids: Sequence[str], at: datetime) -> None:
        if not record_ids:
            return
        with self._connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                f"UPDATE {self._records} SET last_used_at = %s, use_count = use_count + 1 "
                "WHERE id = %s",
                [(to_ts(at), record_id) for record_id in record_ids],
            )

    def delete(self, record_ids: Sequence[str]) -> int:
        if not record_ids:
            return 0
        with self._connection() as conn:
            return int(
                conn.execute(
                    f"DELETE FROM {self._records} WHERE id = ANY(%s)", (list(record_ids),)
                ).rowcount
            )

    def delete_scope(self, scope: Scope) -> list[str]:
        where = [_ISOLATION]
        params = list(scope_parts(scope)[:2])
        if scope.agent is not None:
            where.append("agent = %s")
            params.append(scope.agent)
        if scope.session is not None:
            where.append("session = %s")
            params.append(scope.session)
        rows = self._rows(
            f"DELETE FROM {self._records} WHERE {' AND '.join(where)} RETURNING id", params
        )
        return [row["id"] for row in rows]

    def append_decision(self, decision: Decision) -> None:
        fields = decision_fields(decision)
        columns = ", ".join(fields)
        marks = ", ".join(["%s"] * len(fields))
        with self._connection() as conn:
            conn.execute(
                f"INSERT INTO {self._decisions} ({columns}) VALUES ({marks})",
                tuple(fields.values()),
            )

    def decisions(
        self, scope: Scope, *, record_id: str | None = None, limit: int | None = None
    ) -> list[Decision]:
        where = [_VISIBLE]
        params: list[Any] = list(scope_parts(scope))
        if record_id is not None:
            where.append("(record_id = %s OR related_id = %s)")
            params.extend((record_id, record_id))
        sql = f"SELECT * FROM {self._decisions} WHERE {' AND '.join(where)} ORDER BY seq"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(limit)
        return [to_decision(row) for row in self._rows(sql, params)]

    def close(self) -> None:
        with self._lock:
            self._pool.close()


def _filters(
    scope: Scope,
    exact_scope: bool,
    kinds: Collection[MemoryKind] | None,
    trusts: Collection[Trust] | None,
    as_of: datetime | None,
    include_invalid: bool,
) -> tuple[list[str], list[Any]]:
    where = [_EXACT if exact_scope else _VISIBLE]
    params: list[Any] = list(scope_parts(scope))
    if kinds is not None:
        where.append("kind = ANY(%s)")
        params.append([kind.value for kind in kinds])
    if trusts is not None:
        where.append("trust = ANY(%s)")
        params.append([trust.value for trust in trusts])
    if as_of is not None:
        where.append("valid_from <= %s AND (invalid_at IS NULL OR invalid_at > %s)")
        params.extend((to_ts(as_of), to_ts(as_of)))
    elif not include_invalid:
        where.append("invalid_at IS NULL")
    return where, params
