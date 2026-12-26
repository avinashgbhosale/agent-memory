from __future__ import annotations

from pathlib import Path

from agent_memory import Memory, Scope, SQLiteStore

ALICE = Scope(user="alice")


def test_data_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Memory(SQLiteStore(path)) as memory:
        old = memory.remember("Prefers npm", scope=ALICE, key="pref.pm").record
        memory.remember("Prefers pnpm", scope=ALICE, key="pref.pm")

    with Memory(SQLiteStore(path)) as memory:
        recalled = memory.recall("prefers", scope=ALICE)
        assert [record.text for record in recalled.records] == ["Prefers pnpm"]
        assert len(memory.history(old.id, scope=ALICE)) == 2
        assert len(memory.decisions(scope=ALICE)) == 2


def test_forgotten_text_is_gone_from_the_file(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Memory(SQLiteStore(path)) as memory:
        record = memory.remember("passphrase zebracrossing42", scope=ALICE).record
        memory.remember("Lives in Pune", scope=ALICE)
        memory.forget(record.id, scope=ALICE)
    assert b"zebracrossing42" not in path.read_bytes()
