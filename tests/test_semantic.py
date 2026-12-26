from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from agent_memory import (
    Embedder,
    HashingEmbedder,
    Memory,
    MemoryStore,
    RecencyRanker,
    ReciprocalRankFusion,
    Scope,
    ScoredRecord,
    SQLiteStore,
    VectorSearch,
    cosine_similarity,
)

ALICE = Scope(user="alice")
BOB = Scope(user="bob")
SESSION = Scope(user="alice", session="one")


class FakeEmbedder:
    def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        return [
            (1.0, 0.0) if any(word in text for word in ("car", "automobile")) else (0.0, 1.0)
            for text in texts
        ]


@pytest.fixture
def vector_store(store: MemoryStore) -> MemoryStore:
    if not isinstance(store, VectorSearch):
        pytest.skip("store does not implement VectorSearch")
    return store


def test_semantic_recall_and_filters(vector_store: MemoryStore) -> None:
    memory = Memory(vector_store, embedder=FakeEmbedder())
    shared = memory.remember("owns a car", scope=ALICE).record
    session = memory.remember(
        "drove a car", scope=SESSION, kind="episodic", trust="external"
    ).record
    memory.remember("prefers a car", scope=BOB)
    memory.remember("likes tea", scope=ALICE)

    assert isinstance(memory.ranker, ReciprocalRankFusion)
    assert not vector_store.search(SESSION, "automobile")
    assert memory.recall("automobile", scope=ALICE).records == (shared,)
    assert {r.id for r in memory.recall("automobile", scope=SESSION).records} == {
        shared.id,
        session.id,
    }
    assert (
        memory.recall("automobile", scope=SESSION, kinds=["episodic"]).records[0].id == session.id
    )
    assert (
        memory.recall("automobile", scope=SESSION, trusts=["user_stated"]).records[0].id
        == shared.id
    )
    assert not memory.recall("automobile", scope=SESSION, kinds=[])
    assert not memory.recall("automobile", scope=SESSION, trusts=[])


def test_semantic_recall_tracks_versions(vector_store: MemoryStore) -> None:
    memory = Memory(vector_store, embedder=FakeEmbedder())
    first = memory.remember("owns a car", scope=ALICE, key="vehicle").record
    second = memory.remember("rents a car", scope=ALICE, key="vehicle").record
    third = memory.replace(second.id, "borrowed a car", scope=ALICE).record

    assert not memory.recall("automobile", scope=ALICE, as_of=first.valid_from.replace(year=2000))
    for version in (first, second, third):
        result = memory.recall("automobile", scope=ALICE, as_of=version.valid_from)
        assert [record.id for record in result.records] == [version.id]
    assert [record.id for record in memory.recall("automobile", scope=ALICE).records] == [third.id]
    memory.revert(third.id, scope=ALICE)
    assert [record.id for record in memory.recall("automobile", scope=ALICE).records] == [second.id]


def test_forget_deletes_vectors(vector_store: MemoryStore) -> None:
    assert isinstance(vector_store, VectorSearch)
    memory = Memory(vector_store, embedder=FakeEmbedder())
    old = memory.remember("owns a car", scope=ALICE, key="vehicle").record
    current = memory.replace(old.id, "leases a car", scope=ALICE).record
    session = memory.remember("parked the car", scope=SESSION).record
    other = memory.remember("prefers a car", scope=BOB).record

    assert memory.forget(old.id, scope=ALICE) == 2
    assert memory.forget_all(scope=ALICE) == 1
    for record in (old, current, session):
        vector_store.put(record)
        assert not vector_store.search_vectors(record.scope, (1.0, 0.0), as_of=record.valid_from)
    assert vector_store.search_vectors(BOB, (1.0, 0.0))[0].record.id == other.id


def test_sqlite_vectors_persist(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Memory(SQLiteStore(path), embedder=FakeEmbedder()) as memory:
        record = memory.remember("owns a car", scope=ALICE).record
    with Memory(SQLiteStore(path), embedder=FakeEmbedder()) as reopened:
        assert reopened.recall("automobile", scope=ALICE, touch=False).records == (record,)


def test_reindex_existing_records_in_batches(vector_store: MemoryStore) -> None:
    original = Memory(vector_store)
    old = original.remember("leased it", scope=ALICE, key="car").record
    current = original.replace(old.id, "owns it", scope=ALICE).record
    another = original.remember("drove it", scope=ALICE, key="car.trip").record
    original.remember("parked it", scope=SESSION, key="car")
    batches: list[list[str]] = []

    def embed(texts: Sequence[str]) -> list[Sequence[float]]:
        batches.append(list(texts))
        return FakeEmbedder().embed(texts)

    memory = Memory(vector_store, embedder=embed)
    assert not memory.recall("automobile", scope=ALICE)
    batches.clear()
    assert memory.reindex(scope=BOB) == 0
    assert memory.reindex(scope=ALICE, batch_size=1) == 2
    assert batches == [["drove it car.trip"], ["owns it car"]]
    assert {r.id for r in memory.recall("automobile", scope=SESSION).records} == {
        another.id,
        current.id,
    }
    assert not memory.recall("automobile", scope=ALICE, as_of=old.valid_from)
    assert memory.reindex(scope=ALICE, include_invalid=True) == 3
    assert memory.recall("automobile", scope=ALICE, as_of=old.valid_from).records[0].id == old.id
    with pytest.raises(ValueError, match="batch_size must be positive"):
        memory.reindex(scope=ALICE, batch_size=0)
    with pytest.raises(ValueError, match="requires an embedder and a vector-capable store"):
        original.reindex(scope=ALICE)


class KeywordOnlyStore:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def __getattr__(self, name: str) -> Any:
        if name in ("put_vector", "search_vectors"):
            raise AttributeError(name)
        return getattr(self.store, name)


def test_store_without_vector_search_remains_keyword_only(store: MemoryStore) -> None:
    def unavailable(texts: Sequence[str]) -> list[Sequence[float]]:
        pytest.fail(f"Unexpected embedding request: {texts}")

    memory = Memory(KeywordOnlyStore(store), embedder=unavailable)
    record = memory.remember("owns a car", scope=ALICE).record
    assert isinstance(memory.ranker, RecencyRanker)
    assert memory.recall("car", scope=ALICE).records == (record,)
    assert not memory.recall("automobile", scope=ALICE)
    with pytest.raises(ValueError, match="requires an embedder and a vector-capable store"):
        memory.reindex(scope=ALICE)


def test_noop_and_empty_query_skip_embedding(vector_store: MemoryStore) -> None:
    original = Memory(vector_store)
    record = original.remember("owns a car", scope=ALICE, key="vehicle").record

    def wrong_count(texts: Sequence[str]) -> list[Sequence[float]]:
        return []

    memory = Memory(vector_store, embedder=wrong_count)
    assert memory.remember("owns a car", scope=ALICE, key="vehicle").record == record
    assert memory.recall(" ", scope=ALICE, touch=False).records == (record,)
    with pytest.raises(ValueError, match="one vector per text"):
        memory.recall("automobile", scope=ALICE)
    with pytest.raises(ValueError, match="one vector per text"):
        memory.remember("likes tea", scope=ALICE)
    with pytest.raises(ValueError, match="one vector per text"):
        memory.replace(record.id, "likes tea", scope=ALICE)
    assert memory.recall(scope=ALICE, touch=False).records == (record,)


def test_reciprocal_rank_fusion() -> None:
    memory = Memory()
    older = memory.remember("older", scope=ALICE).record
    shared = memory.remember("shared by both lists", scope=ALICE).record
    newer = memory.remember("newer", scope=ALICE).record
    keyword = [ScoredRecord(older, 40.0), ScoredRecord(shared, 5.0)]
    vectors = [ScoredRecord(newer, 0.9), ScoredRecord(shared, 0.1)]
    ranker = ReciprocalRankFusion(k=10)
    result = ranker.fuse(keyword, vectors, newer.valid_from)

    assert [hit.record for hit in result] == [shared, newer, older]
    assert result[0].score == pytest.approx((1.0 + 1.0 + 0.5) / 12)
    assert ranker.fuse([], [], newer.valid_from) == []
    assert [hit.record for hit in ranker.rank(keyword, newer.valid_from)] == [older, shared]
    with pytest.raises(ValueError, match="k must be positive"):
        ReciprocalRankFusion(k=0)
    with pytest.raises(ValueError, match="weights must be finite and non-negative"):
        ReciprocalRankFusion(vector_weight=-1)


def test_custom_ranker_receives_fused_candidates(vector_store: MemoryStore) -> None:
    class ReverseRanker:
        def rank(self, hits: Sequence[ScoredRecord], now: datetime) -> list[ScoredRecord]:
            return list(reversed(hits))

    memory = Memory(vector_store, embedder=FakeEmbedder(), ranker=ReverseRanker())
    both = memory.remember("owns an automobile", scope=ALICE).record
    vector_only = memory.remember("owns a car", scope=ALICE).record
    assert memory.recall("automobile", scope=ALICE, limit=1).records == (vector_only,)
    assert memory.recall("automobile", scope=ALICE).records[1].id == both.id


def test_hashing_embedder_and_cosine() -> None:
    embedder = HashingEmbedder(64)
    assert isinstance(embedder, Embedder)
    assert embedder.embed([]) == []
    original, similar, blank = embedder.embed(["running a marathon", "run a marathon", " .. "])
    assert len(original) == 64
    assert original == HashingEmbedder(64).embed(["Running a MARATHON!"])[0]
    assert cosine_similarity(original, original) == pytest.approx(1.0)
    assert cosine_similarity(original, similar) > 0.5
    assert cosine_similarity(original, blank) == 0.0
    assert cosine_similarity(original, [1.0]) == 0.0
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [-1.0]) == -1.0
    with pytest.raises(ValueError, match="dimensions must be positive"):
        HashingEmbedder(0)
