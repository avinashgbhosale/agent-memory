from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import pytest

from agent_memory import (
    Action,
    ConsolidationResult,
    LLMExtractor,
    Memory,
    MemoryRecord,
    MemoryStore,
    Scope,
    Trust,
    VectorSearch,
    Verdict,
)

from .conftest import FakeClock

SCOPE = Scope(user="alice", session="s1")
BASE = "Alice prefers pnpm for all new projects"
NEAR = "Alice prefers pnpm for new projects"


class AppendOnly:
    def reconcile(self, candidate: MemoryRecord, existing: Sequence[MemoryRecord]) -> Verdict:
        return Verdict(Action.ADD)


def test_merge_tracks_and_reverts_all_predecessors(memory: Memory, clock: FakeClock) -> None:
    seeder = Memory(memory.store, reconciler=AppendOnly(), clock=clock)
    exact = seeder.remember(BASE.lower(), scope=SCOPE, sources=("one",)).record
    original = seeder.remember(BASE, scope=SCOPE, sources=("two", "one")).record
    primary = seeder.remember(NEAR, scope=SCOPE, sources=("three",)).record
    other_kind = seeder.remember(BASE, scope=SCOPE, kind="episodic").record
    other_trust = seeder.remember(BASE, scope=SCOPE, trust=Trust.EXTERNAL).record
    other_key = seeder.remember(BASE, scope=SCOPE, key="preference.package_manager").record
    other_scope = seeder.remember(BASE, scope=Scope(user="alice")).record
    memory.recall("pnpm", scope=SCOPE)
    before = clock.now
    ids = {exact.id, original.id, primary.id}

    result = memory.consolidate(scope=SCOPE, kinds=["semantic"])
    (merge,) = result.merged
    assert result.retired == ()
    assert merge.action is Action.SUPERSEDE
    assert merge.previous is not None and merge.previous.id == primary.id
    assert merge.record.supersedes == primary.id
    assert merge.record.text == NEAR
    assert merge.record.provenance.sources == ("three", "two", "one")
    assert merge.record.use_count == 3
    assert merge.record.last_used_at == before
    for record in (other_key, other_kind, other_trust, other_scope):
        assert memory.get(record.id, scope=SCOPE).is_current
    for old_id in ids:
        old = memory.get(old_id, scope=SCOPE)
        assert old.invalid_at == merge.record.valid_from
        assert old.superseded_by == merge.record.id
        assert old.valid_at(before)
        assert {record.id for record in memory.history(old_id, scope=SCOPE)} == ids | {
            merge.record.id
        }
    assert {
        entry.related_id
        for entry in memory.decisions(scope=SCOPE, record_id=merge.record.id)
        if entry.action is Action.SUPERSEDE
    } == ids

    assert memory.revert(merge.record.id, scope=SCOPE).id == primary.id
    assert not memory.get(merge.record.id, scope=SCOPE).is_current
    assert all(memory.get(old_id, scope=SCOPE).is_current for old_id in ids)
    assert {
        entry.related_id
        for entry in memory.decisions(scope=SCOPE, record_id=merge.record.id)
        if entry.action is Action.REVERT
    } == ids
    assert memory.forget(exact.id, scope=SCOPE) == 4
    assert memory.get(other_scope.id, scope=SCOPE).is_current


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (" Prefers pnpm on new projects ", "Prefers pnpm on new projects"),
        ("", NEAR),
        ("\ud800", NEAR),
    ],
)
def test_optional_model_merge(memory: Memory, output: str, expected: str) -> None:
    memory.remember(BASE, scope=SCOPE)
    memory.remember(NEAR, scope=SCOPE)

    def complete(prompt: str) -> str:
        assert BASE in prompt and NEAR in prompt
        assert "Do not add new facts" in prompt
        return output

    (merge,) = memory.consolidate(scope=SCOPE, complete=complete).merged
    assert merge.record.text == expected


def test_retire_only_old_unused_records_and_restore(memory: Memory, clock: FakeClock) -> None:
    stale = memory.remember("Rare fallback", scope=SCOPE).record
    used = memory.remember("Current runbook", scope=SCOPE).record
    memory.recall("runbook", scope=SCOPE)
    clock.advance(days=7)
    recent = memory.remember("New event", scope=SCOPE).record
    result = memory.consolidate(scope=SCOPE, retire_unused_older_than=timedelta(days=7))
    assert result.merged == ()
    (retired,) = result.retired
    assert retired.id == stale.id and not retired.is_current
    assert memory.get(used.id, scope=SCOPE).is_current
    assert memory.get(recent.id, scope=SCOPE).is_current
    assert memory.decisions(scope=SCOPE, record_id=stale.id)[-1].action is Action.RETIRE
    assert memory.revert(stale.id, scope=SCOPE).is_current
    assert memory.decisions(scope=SCOPE, record_id=stale.id)[-1].action is Action.REVERT


def test_no_matching_or_similar_records(memory: Memory) -> None:
    assert memory.consolidate(scope=SCOPE) == ConsolidationResult()
    memory.remember(BASE, scope=SCOPE)
    memory.remember(NEAR, scope=SCOPE)
    assert memory.consolidate(scope=SCOPE, kinds=[]) == ConsolidationResult()
    assert memory.consolidate(scope=SCOPE, similarity_threshold=1) == ConsolidationResult()


def test_semantic_recall_after_observe_merge_and_revert(
    store: MemoryStore, clock: FakeClock
) -> None:
    if not isinstance(store, VectorSearch):
        pytest.skip("store does not implement VectorSearch")
    extractor = LLMExtractor(lambda _: f'[{{"text":"{BASE}"}}, {{"text":"{NEAR}"}}]')
    memory = Memory(
        store, extractor=extractor, embedder=lambda texts: [(1.0, 0.0) for _ in texts], clock=clock
    )
    observed = memory.observe([{"role": "user", "content": BASE}], scope=SCOPE)
    ids = {result.record.id for result in observed}
    assert len(ids) == 2
    query = "package manager"
    assert not store.search(SCOPE, query)
    assert {record.id for record in memory.recall(query, scope=SCOPE).records} == ids

    (merge,) = memory.consolidate(scope=SCOPE).merged
    assert [record.id for record in memory.recall(query, scope=SCOPE).records] == [merge.record.id]
    memory.revert(merge.record.id, scope=SCOPE)
    assert {record.id for record in memory.recall(query, scope=SCOPE).records} == ids


@pytest.mark.parametrize("threshold", [0, -1, 1.1, float("nan")])
def test_rejects_invalid_retirement_or_similarity_parameters(threshold: float) -> None:
    memory = Memory()
    with pytest.raises(ValueError, match="similarity_threshold"):
        memory.consolidate(scope=SCOPE, similarity_threshold=threshold)
    with pytest.raises(ValueError, match="retire_unused_older_than"):
        memory.consolidate(scope=SCOPE, retire_unused_older_than=timedelta(days=-1))
