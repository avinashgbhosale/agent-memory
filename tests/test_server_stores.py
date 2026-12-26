from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pytest

from agent_memory import Action, Decision, MemoryRecord, PostgresStore, RedisStore, Scope, Trust

if TYPE_CHECKING:
    from agent_memory import MemoryStore


@pytest.mark.parametrize(
    ("store_class", "package", "extra"),
    [(PostgresStore, "psycopg", "postgres"), (RedisStore, "redis", "redis")],
)
def test_missing_optional_dependency(
    store_class: type[PostgresStore] | type[RedisStore],
    package: str,
    extra: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, package, None)
    if package == "psycopg":
        monkeypatch.setitem(sys.modules, "psycopg.rows", None)
    with pytest.raises(ImportError, match=rf'pip install "agent-memory\[{extra}\]"'):
        store_class("")


def test_postgres_schema_version(postgres_config: tuple[str, str]) -> None:
    import psycopg
    from psycopg import sql

    url, schema = postgres_config
    store = PostgresStore(url, schema=schema)
    try:
        assert store.get("missing") is None
        with psycopg.connect(url) as conn:
            table = sql.Identifier(schema, "schema_version")
            assert conn.execute(sql.SQL("SELECT version FROM {}").format(table)).fetchall() == [
                (1,)
            ]
            conn.execute(sql.SQL("INSERT INTO {} VALUES (2, 0)").format(table))
    finally:
        store.close()
    reopened = PostgresStore(url, schema=schema)
    try:
        with pytest.raises(RuntimeError, match="Unsupported PostgresStore schema version: 2"):
            reopened.get("missing")
    finally:
        reopened.close()


def test_redis_schema_version(redis_config: tuple[str, str]) -> None:
    from redis import Redis

    url, prefix = redis_config
    store = RedisStore(url, prefix=prefix)
    try:
        assert store.get("missing") is None
        with Redis.from_url(url) as client:
            assert client.get(f"{prefix}:schema_version") == b"1"
            client.set(f"{prefix}:schema_version", "2")
    finally:
        store.close()
    reopened = RedisStore(url, prefix=prefix)
    try:
        with pytest.raises(RuntimeError, match="Unsupported RedisStore schema version: 2"):
            reopened.get("missing")
    finally:
        reopened.close()


def test_store_scope_filters_and_microseconds(store: MemoryStore) -> None:
    at = datetime(9990, 1, 1, 8, 0, 0, 123456, tzinfo=timezone(timedelta(hours=2)))
    end = at + timedelta(microseconds=1)
    scope = Scope(tenant="t", user="u", agent="a", session="s")
    shared_scope = replace(scope, agent=None, session=None)
    other_scope = replace(scope, agent="other")
    record = MemoryRecord(
        id="a",
        text="fact",
        key="fallback.keyword",
        scope=scope,
        created_at=at,
        valid_from=at,
        invalid_at=end,
        trust=Trust.EXTERNAL,
    )
    shared = replace(record, id="b", scope=shared_scope, invalid_at=None, supersedes="a")
    hidden = replace(shared, id="c", scope=other_scope, supersedes=None)
    for item in (record, shared, hidden):
        store.put(item)
    assert store.get("a") == record
    assert store.query(scope, as_of=at, exact_scope=True) == [record]
    assert store.query(scope, as_of=end, exact_scope=True, include_invalid=True) == []
    assert store.query(scope, include_invalid=True, exact_scope=True) == [record]
    assert store.query(scope, key=record.key, fingerprint=record.fingerprint) == [shared]
    assert store.query(scope, key="missing", fingerprint=record.fingerprint) == []
    assert store.query(scope, key=record.key, fingerprint="missing") == []
    assert store.query(scope, trusts=[]) == []
    assert [hit.record for hit in store.search(scope, "(@keyword*)", as_of=end)] == [shared]
    assert store.search(scope, "*") == []
    assert store.successors("a") == [shared]

    store.touch(["b", "missing", "b"], end)
    updated = store.get("b")
    assert updated is not None
    assert updated.last_used_at == end
    assert updated.use_count == 2
    if isinstance(store, (PostgresStore, RedisStore)):
        assert updated.last_used_at.tzinfo is timezone.utc

    entries = [
        Decision("1", end, Action.ADD, shared_scope, "b", "a"),
        Decision("2", end, Action.ADD, other_scope, "c"),
        Decision("3", at, Action.FORGET, scope, "a"),
    ]
    for entry in entries:
        store.append_decision(entry)
    assert store.decisions(scope, record_id="a") == [entries[0], entries[2]]
    assert store.decisions(scope, record_id="a", limit=1) == entries[:1]
    assert store.decisions(scope, record_id="missing") == []

    replacement = replace(shared, text="new content", key=None, supersedes=None, scope=other_scope)
    store.put(replacement)
    assert store.search(scope, "keyword", as_of=end) == []
    assert store.successors("a") == []
    assert store.delete(["a", "missing", "a"]) == 1
    assert sorted(store.delete_scope(shared_scope)) == ["b", "c"]
    assert store.query(other_scope, include_invalid=True) == []
    assert store.decisions(scope, record_id="a") == [entries[0], entries[2]]


def test_redis_fallback_removes_keyword_index_entries(redis_config: tuple[str, str]) -> None:
    from redis import Redis

    url, prefix = redis_config
    store = RedisStore(url, prefix=prefix, use_redisearch=False)
    scope = Scope(user="alice")
    try:
        record = MemoryRecord("id", "needle", scope, key="key-only")
        store.put(record)
        assert [hit.record for hit in store.search(scope, "only")] == [record]
        assert store.delete(["id"]) == 1
        assert store.search(scope, "needle") == []
        with Redis.from_url(url) as client:
            assert set(client.scan_iter(match=f"{prefix}:*")) == {
                f"{prefix}:schema_version".encode(),
            }
    finally:
        store.close()
