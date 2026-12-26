from __future__ import annotations

import json

import pytest

from agent_memory import Memory, MemoryTools, Scope, Trust


def test_tool_round_trip(memory: Memory) -> None:
    scope = Scope(user="alice")
    tools = MemoryTools(memory, scope, writer="planner", default_trust=Trust.TOOL_OUTPUT)

    assert tools.memory_search() == {"records": [], "context": "", "truncated": False}
    first = tools.call("memory_save", {"text": "Prefers pnpm", "key": "package_manager"})
    second = tools.memory_save("Prefers bun", key="package_manager")
    record_id = second["record"]["id"]
    assert first["action"] == "add"
    assert second["action"] == "supersede"
    record = memory.get(record_id, scope=scope)
    assert record.provenance.writer == "planner"
    assert record.trust is Trust.TOOL_OUTPUT

    search = tools.call("memory_search", {"query": "bun", "kinds": ["semantic"], "limit": 1})
    assert search["records"] == [second["record"]]
    assert "Prefers bun" in search["context"]
    assert not tools.memory_search(kinds=["episodic"])["records"]

    history = tools.memory_history(record_id)
    assert [item["text"] for item in history["records"]] == ["Prefers pnpm", "Prefers bun"]
    assert [item["is_current"] for item in history["records"]] == [False, True]
    assert json.loads(json.dumps([first, second, search, history])) == [
        first,
        second,
        search,
        history,
    ]
    assert tools.memory_forget(record_id, reason="user request") == {"deleted": 2}
    assert memory.decisions(scope=scope, record_id=record_id)[-1].reason == "user request"
    assert not tools.memory_search()["records"]


def test_tools_cannot_access_other_users(memory: Memory) -> None:
    alice = MemoryTools(memory, Scope(user="alice"))
    bob = MemoryTools(memory, Scope(user="bob"))
    saved = bob.memory_save("Prefers bun")
    record_id = saved["record"]["id"]

    assert not alice.memory_search("bun")["records"]
    assert (
        alice.memory_history(record_id)
        == alice.memory_history("missing")
        == {"error": "Memory record not found"}
    )
    assert (
        alice.memory_forget(record_id)
        == alice.memory_forget("missing")
        == {"error": "Memory record not found"}
    )
    assert bob.memory_search()["records"] == [saved["record"]]
    with pytest.raises(TypeError, match="scope"):
        alice.call("memory_search", {"scope": {"user": "bob"}})


def test_tool_schema_and_dispatch() -> None:
    tools = MemoryTools(Memory(), Scope(user="alice"))
    schemas = json.loads(json.dumps(tools.schemas()))
    assert {item["name"]: item["parameters"]["required"] for item in schemas} == {
        "memory_search": [],
        "memory_save": ["text"],
        "memory_forget": ["record_id"],
        "memory_history": ["record_id"],
    }
    for spec, schema in zip(tools.specs(), schemas, strict=True):
        assert spec.schema == schema
        assert schema["parameters"]["type"] == "object"
        assert schema["parameters"]["additionalProperties"] is False
        assert "scope" not in schema["parameters"]["properties"]
    with pytest.raises(KeyError, match="forget_all"):
        tools.call("forget_all", {})
    with pytest.raises(TypeError, match="text"):
        tools.call("memory_save", {})
    with pytest.raises(ValueError, match="text"):
        tools.memory_save(" ")


def test_tool_context_budget() -> None:
    tools = MemoryTools(Memory(), Scope(user="alice"), default_max_tokens=0)
    saved = tools.memory_save("Prefers pnpm")
    assert saved["record"]["trust"] == "agent_inferred"
    assert tools.memory_search() == {
        "records": [saved["record"]],
        "context": "",
        "truncated": True,
    }
    assert "Prefers pnpm" in tools.memory_search(max_tokens=100)["context"]
