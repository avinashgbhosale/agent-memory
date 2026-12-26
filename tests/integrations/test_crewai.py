import asyncio
from datetime import datetime, timezone

import pytest

from agent_memory import Memory, Scope

crew = pytest.importorskip("crewai.memory")
storage = pytest.importorskip("crewai.memory.storage.backend")


def test_crewai_storage(memory: Memory) -> None:
    from agent_memory.integrations.crewai import CrewAIStorageBackend

    alice = Scope(user="alice")
    backend = CrewAIStorageBackend(memory, alice)
    other = CrewAIStorageBackend(memory, Scope(user="bob"))
    assert isinstance(backend, storage.StorageBackend)
    assert crew.Memory(storage=backend).storage is backend
    memory.remember("ordinary memory", scope=alice)
    assert backend.count() == 0
    assert backend.get_record("not-found") is None
    assert backend.search([1, 0]) == []
    assert backend.get_scope_info("/missing").child_scopes == []

    old = datetime(2026, 1, 1, tzinfo=timezone.utc)
    new = datetime(2026, 2, 1, tzinfo=timezone.utc)
    first = crew.MemoryRecord(
        id="one",
        content="Same text",
        scope="/team/dev/tools",
        categories=["tool", "tool"],
        embedding=[2, 0],
        created_at=old,
    )
    second = crew.MemoryRecord(
        id="two",
        content="Same text",
        scope="/team/dev",
        categories=["tool", "build"],
        embedding=[1, 1],
        created_at=new,
    )
    third = crew.MemoryRecord(
        id="three",
        content="Ops",
        scope="/team/ops",
        categories=["ops"],
        embedding=[0, 1],
        created_at=new,
    )
    outside = crew.MemoryRecord(
        id="outside", content="Other", scope="/teammate", embedding=[1], created_at=new
    )
    backend.save([first, second, third, outside])
    other.save([first])
    assert backend.get_record(first.id).embedding == [2, 0]
    assert [r.id for r in backend.list_records("/team/dev")] == ["two", "one"]
    assert [r.id for r in backend.list_records("/team/dev", limit=1, offset=1)] == ["one"]
    assert backend.list_scopes() == ["/team", "/teammate"]
    assert backend.list_scopes("/team") == ["/team/dev", "/team/ops"]
    assert backend.list_categories("/team/dev") == {"tool": 2, "build": 1}
    assert backend.count("/team") == 3
    info = backend.get_scope_info("/team/dev")
    assert (info.record_count, info.oldest_record, info.newest_record) == (2, old, new)
    assert info.child_scopes == ["/team/dev/tools"]

    hits = backend.search([1, 0], categories=["tool"], min_score=0.5)
    assert [record.id for record, _ in hits] == ["one", "two"]
    assert [score for _, score in hits] == pytest.approx([1, 2**-0.5])
    assert backend.search([0, 0]) == []
    assert [r.id for r, _ in backend.search([1, 0])] == ["one", "two", "three"]
    backend.update(first.model_copy(update={"content": "Revised", "metadata": {"source": "test"}}))
    assert backend.get_record(first.id).content == "Revised"
    assert backend.search([1, 0], metadata_filter={"source": "test"})[0][0].id == first.id
    assert backend.delete("/team", older_than=new, metadata_filter={"source": "test"}) == 1
    assert backend.delete(record_ids=[]) == 0
    assert backend.get_record(first.id) is None
    assert other.get_record(first.id).content == "Same text"
    backend.reset("/team/dev")
    assert backend.count("/team") == 1
    backend.reset()
    assert backend.count() == 0 and other.count() == 1
    assert [r.text for r in memory.recall(scope=alice).records] == ["ordinary memory"]


def test_crewai_async_storage(memory: Memory) -> None:
    from agent_memory.integrations.crewai import CrewAIStorageBackend

    backend = CrewAIStorageBackend(memory, Scope(user="alice"))
    record = crew.MemoryRecord(content="Prefers pnpm", embedding=[1, 0])

    async def run() -> None:
        assert await backend.asearch([1, 0]) == []
        await backend.asave([record])
        assert await backend.asearch([1, 0], min_score=0.5) == [(record, 1)]
        assert await backend.adelete(record_ids=[record.id]) == 1
        assert await backend.adelete(record_ids=[record.id]) == 0

    asyncio.run(run())
