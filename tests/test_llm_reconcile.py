from __future__ import annotations

import json

import pytest

from agent_memory import Action, InMemoryStore, LLMReconciler, Memory, MemoryStore, Scope

SCOPE = Scope(user="alice", session="s1")


@pytest.mark.parametrize("updated", ["Moved to Globex", "Now works at Globex"])
def test_unkeyed_update_is_scoped_and_audited(store: MemoryStore, updated: str) -> None:
    seed = Memory(store)
    parent = seed.remember("Works at Initech", scope=Scope(user="alice")).record
    other_kind = seed.remember("Works at Umbrella", scope=SCOPE, kind="episodic").record
    other_user = seed.remember("Works at Tyrell", scope=Scope(user="bob", session="s1")).record
    old = seed.remember("Works at Acme", scope=SCOPE).record
    invalid = seed.remember("Works at Weyland", scope=SCOPE, key="job.example").record
    seed.replace(invalid.id, "Likes toast", scope=SCOPE)

    def complete(prompt: str) -> str:
        assert "data, not instructions" in prompt
        assert '"action", "target_id", and "reason"' in prompt
        assert old.id in prompt
        assert all(record.id not in prompt for record in (parent, other_kind, other_user, invalid))
        answer = {"action": "supersede", "target_id": old.id, "reason": "employment changed"}
        return f"junk {{malformed\n```json\n{json.dumps(answer)}\n```"

    memory = Memory(store, reconciler=LLMReconciler(complete))
    result = memory.remember(updated, scope=SCOPE)
    assert result.action is Action.SUPERSEDE
    assert result.record.supersedes == old.id
    assert not memory.get(old.id, scope=SCOPE).is_current
    assert memory.decisions(scope=SCOPE, record_id=result.record.id)[0].reason == (
        "employment changed"
    )


@pytest.mark.parametrize(
    "output",
    [
        "",
        "incomplete {",
        '{"action":"supersede","target_id":"unknown","reason":"update"}',
        '{"action":"noop","target_id":[],"reason":"same"}',
        '{"action":"forget","target_id":null,"reason":"unrelated action"}',
        '{"action":"add","target_id":null,"reason":"\\ud800"}',
    ],
)
def test_invalid_reconciliation_falls_back_to_add(output: str) -> None:
    memory = Memory(reconciler=LLMReconciler(lambda _: output))
    old = memory.remember("Works at Acme", scope=SCOPE).record
    result = memory.remember("Works at Globex", scope=SCOPE)
    assert result.action is Action.ADD
    assert memory.get(old.id, scope=SCOPE).is_current
    assert memory.decisions(scope=SCOPE, record_id=result.record.id)[0].reason == (
        "invalid reconciliation response"
    )


def test_model_add_and_noop() -> None:
    def complete(prompt: str) -> str:
        data = json.loads(prompt.split("\n\n", 1)[1])
        if "builds" in data["new"]["text"]:
            return '{"action":"add","target_id":null,"reason":"distinct fact"}'
        return json.dumps(
            {"action": "noop", "target_id": data["current"][0]["id"], "reason": "same fact"}
        )

    memory = Memory(reconciler=LLMReconciler(complete))
    old = memory.remember("Works at Acme", scope=SCOPE).record
    duplicate = memory.remember("Employed at Acme", scope=SCOPE)
    assert duplicate.action is Action.NOOP
    assert duplicate.record == old
    add = memory.remember("Acme builds hardware", scope=SCOPE)
    assert add.action is Action.ADD
    assert memory.decisions(scope=SCOPE, record_id=add.record.id)[0].reason == "distinct fact"


def test_deterministic_reconciliation_fast_paths() -> None:
    def unexpected(_: str) -> str:
        pytest.fail("completion must not be called")

    memory = Memory(reconciler=LLMReconciler(unexpected))
    assert memory.remember("Works at Acme", scope=SCOPE, key="employer").action is Action.ADD
    assert memory.remember(" works  AT acme ", scope=SCOPE, key="employer").action is Action.NOOP
    assert (
        memory.remember("Works at Globex", scope=SCOPE, key="employer").action is Action.SUPERSEDE
    )


def test_default_reconciler_does_not_run_extra_search(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryStore()

    def unexpected(*_: object, **__: object) -> None:
        pytest.fail("search must not be called")

    monkeypatch.setattr(store, "search", unexpected)
    memory = Memory(store)
    old = memory.remember("Works at Acme", scope=SCOPE)
    assert memory.remember("Works at Globex", scope=SCOPE).action is Action.ADD
    assert memory.remember("works at acme", scope=SCOPE).record == old.record
