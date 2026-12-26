import asyncio

import pytest

from agent_memory import AsyncMemory, Memory, Scope

framework = pytest.importorskip("autogen_core")
protocol = pytest.importorskip("autogen_core.memory")
context = pytest.importorskip("autogen_core.model_context")
models = pytest.importorskip("autogen_core.models")


def test_autogen_memory(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_memory.integrations.autogen import AutoGenMemory

    scope = Scope(user="alice")
    closed: list[bool] = []
    monkeypatch.setattr(memory, "close", lambda: closed.append(True))
    mem = AutoGenMemory(AsyncMemory(memory), scope)
    assert isinstance(mem, protocol.Memory)

    async def run() -> None:
        ctx = context.BufferedChatCompletionContext(5)
        assert (await mem.update_context(ctx)).memories.results == []
        assert await ctx.get_messages() == []
        await mem.add(
            protocol.MemoryContent(
                content="Use pnpm", mime_type="text/markdown", metadata={"source": "test"}
            )
        )
        await mem.add(
            protocol.MemoryContent(content={"tool": "uv"}, mime_type=protocol.MemoryMimeType.JSON)
        )
        memory.remember("Use pnpm for Bob", scope=Scope(user="bob"))
        found = (await mem.query("pnpm")).results
        assert [item.content for item in found] == ["Use pnpm"]
        assert found[0].mime_type == protocol.MemoryMimeType.MARKDOWN
        assert found[0].metadata["source"] == "test"
        assert (await mem.query("uv")).results[0].content == {"tool": "uv"}
        await ctx.add_message(models.UserMessage(content="pnpm", source="user"))
        matches = await mem.update_context(ctx)
        assert matches.memories.results == found
        message = (await ctx.get_messages())[-1]
        assert isinstance(message, models.SystemMessage)
        assert "<memories>" in message.content and "Use pnpm" in message.content

        with pytest.raises(ValueError, match="MIME"):
            await mem.add(
                protocol.MemoryContent(content=b"data", mime_type=protocol.MemoryMimeType.BINARY)
            )
        cancelled = framework.CancellationToken()
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await mem.query("pnpm", cancelled)

        await mem.clear()
        assert (await mem.query("")).results == []
        assert memory.recall(scope=Scope(user="bob"))
        await mem.close()

    asyncio.run(run())
    assert closed == [True]
