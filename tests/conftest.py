from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_memory import InMemoryStore, Memory, MemoryStore, SQLiteStore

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


@pytest.fixture(params=["memory", "sqlite", "sqlite-file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[MemoryStore]:
    built: MemoryStore
    if request.param == "memory":
        built = InMemoryStore()
    elif request.param == "sqlite":
        built = SQLiteStore()
    else:
        built = SQLiteStore(tmp_path / "memory.db")
    yield built
    built.close()


@pytest.fixture
def memory(store: MemoryStore, clock: FakeClock) -> Memory:
    return Memory(store, clock=clock)
