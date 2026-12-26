from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from agent_memory import InMemoryStore, Memory, MemoryStore, PostgresStore, RedisStore, SQLiteStore

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


class FakeClock:
    """A clock that moves forward one second each time it is read."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def postgres_config() -> Iterator[tuple[str, str]]:
    url = os.environ.get("AGENT_MEMORY_POSTGRES_URL")
    if not url:
        pytest.skip("AGENT_MEMORY_POSTGRES_URL not set")
    import psycopg
    from psycopg import sql

    schema = f"memory_test_{uuid4().hex}"
    try:
        yield url, schema
    finally:
        with psycopg.connect(url) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def redis_config() -> Iterator[tuple[str, str]]:
    url = os.environ.get("AGENT_MEMORY_REDIS_URL")
    if not url:
        pytest.skip("AGENT_MEMORY_REDIS_URL not set")
    from redis import Redis
    from redis.exceptions import ResponseError

    prefix = f"memory_test_{uuid4().hex}"
    try:
        yield url, prefix
    finally:
        with Redis.from_url(url) as client:
            try:
                client.execute_command("FT.DROPINDEX", f"{prefix}:search")
            except ResponseError as exc:
                if "unknown command" not in str(exc).lower() and str(exc) != "Unknown Index name":
                    raise
            for key in client.scan_iter(match=f"{prefix}:*"):
                client.delete(key)


@pytest.fixture(params=["memory", "sqlite", "sqlite-file", "postgres", "redis", "redis-fallback"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[MemoryStore]:
    built: MemoryStore
    if request.param == "memory":
        built = InMemoryStore()
    elif request.param == "sqlite":
        built = SQLiteStore()
    elif request.param == "sqlite-file":
        built = SQLiteStore(tmp_path / "memory.db")
    elif request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        built = PostgresStore(url, schema=schema)
    else:
        url, prefix = request.getfixturevalue("redis_config")
        mode = False if request.param == "redis-fallback" else None
        built = RedisStore(url, prefix=prefix, use_redisearch=mode)
    try:
        yield built
    finally:
        built.close()


@pytest.fixture
def memory(store: MemoryStore, clock: FakeClock) -> Memory:
    return Memory(store, clock=clock)
