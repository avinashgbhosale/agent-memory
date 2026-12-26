from __future__ import annotations

import json
from uuid import UUID, uuid4

import pytest

from agent_memory import Memory, Scope, Trust, export_records, import_records


@pytest.mark.parametrize("format", ["jsonl", "mif", "ump"])
def test_history_round_trip(memory: Memory, format: str) -> None:
    alice = Scope(tenant="org", user="alice", agent="planner")
    bob = Scope(tenant="org", user="bob")
    memory.remember("pnpm", scope=alice, key="package", data={"labels": ["café\u2028ok"]})
    latest = memory.remember(
        "bun", scope=alice, key="package", trust=Trust.TOOL_OUTPUT, sources=("docs",)
    ).record
    memory.recall("bun", scope=alice)
    memory.remember("private record", scope=bob)
    expected = memory.history(latest.id, scope=alice)
    payload = export_records(memory, scope=alice, format=format)
    assert "private record" not in payload
    if format == "mif":
        current, retired = json.loads(payload)["memories"]
        assert UUID(current["id"]).version == 4
        assert current["parent_id"] == retired["id"]
    if format == "ump":
        current, retired = (json.loads(line) for line in payload.strip().split("\n"))
        assert current["ump"] == "1.0"
        assert current["supersedes"] == [retired["id"]]
        assert retired["time"]["valid_to"] is not None

    with Memory() as copy:
        assert copy.import_(payload, format=format) == 2
        assert copy.history(latest.id, scope=alice) == expected
        assert copy.decisions(scope=alice) == []
        memory.forget_all(scope=alice)
        assert import_records(memory, copy.export(scope=alice, format=format), format=format) == 2
        assert memory.history(latest.id, scope=alice) == expected

    with Memory() as copy:
        current_only = memory.export(scope=alice, format=format, include_invalid=False)
        assert copy.import_(current_only, format=format, scope=bob) == 1
        assert copy.get(latest.id, scope=bob).supersedes == expected[0].id
        with pytest.raises(ValueError, match="different scope"):
            copy.import_(payload, format=format)


def test_empty_exports_and_checksum(memory: Memory) -> None:
    scope = Scope(user="alice")
    assert memory.import_(memory.export(scope=scope)) == 0
    assert memory.import_(memory.export(scope=scope, format="ump"), format="ump") == 0
    data = json.loads(memory.export(scope=scope, format="mif"))
    assert memory.import_(json.dumps(data), format="mif") == 0
    data["memories"].append({"content": "tampered"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        memory.import_(json.dumps(data), format="mif")


def test_foreign_mif_preserves_unknown_type(memory: Memory) -> None:
    id_ = str(uuid4())
    doc = {
        "mif_version": "2.0",
        "export_meta": {"user_id": "alice"},
        "memories": [
            {
                "id": id_,
                "content": "Draft a plan",
                "created_at": "2026-01-01T00:00:00Z",
                "memory_type": "task",
            }
        ],
    }
    assert memory.import_(json.dumps(doc), format="mif") == 1
    scope = Scope(user="alice")
    assert memory.get(id_, scope=scope).trust is Trust.EXTERNAL
    assert (
        json.loads(memory.export(scope=scope, format="mif"))["memories"][0]["memory_type"] == "task"
    )


def test_rejects_cyclic_or_cross_scope_history(memory: Memory) -> None:
    alice = Scope(user="alice")
    record = memory.remember("old", scope=alice).record
    row = json.loads(memory.export(scope=alice))
    row["id"] = "other"
    row["supersedes"] = "other"
    with pytest.raises(ValueError, match="cycle"):
        memory.import_(json.dumps(row))
    row["supersedes"] = record.id
    with pytest.raises(ValueError, match="one scope"):
        memory.import_(json.dumps(row), scope=Scope(user="bob"))
    assert memory.store.get("other") is None


def test_ump_json_array_and_policy_rejection(memory: Memory) -> None:
    scope = Scope(user="alice")
    row = {
        "ump": "1.0",
        "id": "urn:ump:example",
        "kind": "semantic",
        "body": {"text": "fact"},
        "scope": {"owner": "alice"},
        "time": {"created": "2026-01-01T00:00:00Z"},
        "lifecycle": {"status": "tombstoned"},
    }
    assert memory.import_(json.dumps([row]), format="ump") == 1
    assert not memory.get("urn:ump:example", scope=scope).is_current
    row["consent"] = {"exportable": False}
    with pytest.raises(ValueError, match="consent policies"):
        memory.import_(json.dumps([row]), format="ump")
