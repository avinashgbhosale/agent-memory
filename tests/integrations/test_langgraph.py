import asyncio

import pytest

from agent_memory import Memory, Scope

base = pytest.importorskip("langgraph.store.base")
pytest.importorskip("langchain_core.tools")


def test_langgraph_store(memory: Memory) -> None:
    from agent_memory.integrations.langgraph import LangGraphMemoryStore

    alice = Scope(user="alice")
    store = LangGraphMemoryStore(memory, alice)
    bob = LangGraphMemoryStore(memory, Scope(user="bob"))
    assert isinstance(store, base.BaseStore)
    assert store.get(("prefs",), "package") is None
    assert store.search(()) == store.list_namespaces() == []
    ops = [
        base.PutOp(("prefs", "dev"), "package", {"text": "Likes pnpm", "rank": 3}),
        base.GetOp(("prefs", "dev"), "package"),
    ]
    assert store.batch(ops) == [None, None]
    first = store.get(("prefs", "dev"), "package")
    assert first.value == {"text": "Likes pnpm", "rank": 3}
    first.value["text"] = "not persisted"
    store.put(("prefs", "dev"), "package", {"text": "Likes bun", "rank": 4}, index=["text"])
    updated = store.get(("prefs", "dev"), "package")
    assert updated.created_at == first.created_at < updated.updated_at
    store.put(("prefs", "dev"), "hidden", {"text": "bun", "rank": 9}, index=False)
    store.put(("prefs", "ops"), "tool", {"text": "bun", "rank": 2})
    assert [
        item.key for item in store.search(("prefs",), query="bun", filter={"rank": {"$gte": 3}})
    ] == ["package"]
    assert len(store.search(("prefs",), limit=1, offset=1)) == 1
    assert store.list_namespaces(prefix=("prefs",), suffix=("*",), max_depth=1) == [("prefs",)]
    assert store.list_namespaces(prefix=("prefs",), offset=1) == [("prefs", "ops")]
    assert bob.search(("prefs",)) == []
    bob.delete(("prefs", "dev"), "package")
    assert store.get(("prefs", "dev"), "package").value["text"] == "Likes bun"

    async def run() -> None:
        ns = ("prefs", "dev")
        result = await store.abatch([base.GetOp(ns, "package"), base.PutOp(ns, "package", None)])
        assert result[0].value["text"] == "Likes bun"
        assert result[1] is None
        assert await store.aget(ns, "package") is None

    asyncio.run(run())
    with pytest.raises(NotImplementedError):
        store.batch([base.PutOp(("prefs",), "ttl", {"text": "expires"}, ttl=1)])


def test_langgraph_tools(memory: Memory) -> None:
    from agent_memory.integrations.langgraph import langgraph_tools

    alice = {tool.name: tool for tool in langgraph_tools(memory, Scope(user="alice"))}
    bob = {tool.name: tool for tool in langgraph_tools(memory, Scope(user="bob"))}
    saved = bob["memory_save"].invoke({"text": "Prefers pnpm"})
    assert alice["memory_search"].invoke({"query": "pnpm"})["records"] == []
    assert "error" in alice["memory_forget"].invoke({"record_id": saved["record"]["id"]})
    assert "scope" not in alice["memory_search"].args
    assert len(asyncio.run(bob["memory_search"].ainvoke({"query": "pnpm"}))["records"]) == 1
