from __future__ import annotations

import asyncio
import inspect
import threading
from datetime import timedelta

import pytest

from agent_memory import (
    Action,
    AsyncMemory,
    ConsolidationResult,
    HashingEmbedder,
    LLMExtractor,
    Memory,
    RecordNotFoundError,
    Scope,
    SQLiteStore,
    Trust,
)


def test_method_signatures() -> None:
    for name, method in inspect.getmembers(Memory, inspect.isfunction):
        if not name.startswith("_"):
            wrapped = getattr(AsyncMemory, name)
            assert inspect.iscoroutinefunction(wrapped)
            assert inspect.signature(wrapped) == inspect.signature(method)


def test_memory_lifecycle(memory: Memory) -> None:
    scope = Scope(user="alice")
    other = Scope(user="bob")

    async def run() -> None:
        async_memory = AsyncMemory(memory)
        assert async_memory.memory is memory
        assert not await async_memory.recall(scope=scope)

        before = await async_memory.remember(
            "Prefers pnpm", scope=scope, key="package_manager", sources=["message-1"]
        )
        after = await async_memory.replace(before.record.id, "Prefers bun", scope=scope)
        assert after.action is Action.SUPERSEDE
        assert await async_memory.get(after.record.id, scope=scope) == after.record
        assert (await async_memory.recall("bun", scope=scope, touch=False)).records == (
            after.record,
        )
        assert not await async_memory.recall("bun", scope=other)
        with pytest.raises(RecordNotFoundError):
            await async_memory.get(after.record.id, scope=other)

        history = await async_memory.history(before.record.id, scope=scope)
        assert [record.text for record in history] == ["Prefers pnpm", "Prefers bun"]
        assert (await async_memory.revert(after.record.id, scope=scope)).id == before.record.id
        assert await async_memory.forget(before.record.id, scope=scope, reason="obsolete") == 2
        assert not await async_memory.recall(scope=scope)
        with pytest.raises(RecordNotFoundError):
            await async_memory.history(before.record.id, scope=scope)
        decisions = await async_memory.decisions(scope=scope, record_id=before.record.id)
        assert decisions[-1].reason == "obsolete"

        await async_memory.remember("Prefers npm", scope=scope)
        assert await async_memory.forget_all(scope=scope, reason="reset") == 1
        assert await async_memory.forget_all(scope=scope) == 0

    asyncio.run(run())


def test_observe_and_consolidate() -> None:
    scope = Scope(user="alice")
    worker_threads: list[int] = []

    def complete(prompt: str) -> str:
        assert "Prefers pnpm" in prompt
        worker_threads.append(threading.get_ident())
        return '[{"text":"Prefers pnpm","sources":[0]}]'

    async def run() -> None:
        async with AsyncMemory() as memory:
            with pytest.raises(ValueError, match="requires an extractor"):
                await memory.observe([], scope=scope)

        async with AsyncMemory(extractor=LLMExtractor(complete)) as memory:
            assert await memory.observe([], scope=scope) == []
            assert await memory.consolidate(scope=scope) == ConsolidationResult()
            with pytest.raises(ValueError, match="similarity_threshold"):
                await memory.consolidate(scope=scope, similarity_threshold=0)

            (result,) = await memory.observe(
                [{"role": "user", "content": "Prefers pnpm", "id": "message-1"}],
                scope=scope,
                trust=Trust.TOOL_OUTPUT,
                writer="conversation",
                sources=("extra",),
            )
            assert result.record.trust is Trust.TOOL_OUTPUT
            assert result.record.provenance.writer == "conversation"
            assert result.record.provenance.sources == ("extra", "message-1")

            consolidated = await memory.consolidate(
                scope=scope, kinds=["semantic"], retire_unused_older_than=timedelta(0)
            )
            assert [record.id for record in consolidated.retired] == [result.record.id]
            assert not await memory.recall(scope=scope)

    asyncio.run(run())
    assert len(worker_threads) == 1 and worker_threads[0] != threading.get_ident()


def test_reindex() -> None:
    scope = Scope(user="alice")

    async def run() -> None:
        async with AsyncMemory() as memory:
            with pytest.raises(ValueError, match="requires an embedder"):
                await memory.reindex(scope=scope)

        async with AsyncMemory(embedder=HashingEmbedder()) as memory:
            assert await memory.reindex(scope=scope) == 0
            with pytest.raises(ValueError, match="batch_size must be positive"):
                await memory.reindex(scope=scope, batch_size=0)
            result = await memory.remember("Prefers pnpm", scope=scope)
            await memory.replace(result.record.id, "Prefers bun", scope=scope)
            assert await memory.reindex(scope=scope) == 1
            assert await memory.reindex(scope=scope, include_invalid=True, batch_size=1) == 2

    asyncio.run(run())


def test_export_and_import() -> None:
    alice, bob = Scope(user="alice"), Scope(user="bob")

    async def run() -> None:
        async with AsyncMemory() as source, AsyncMemory() as target:
            assert await target.import_(await source.export(scope=alice)) == 0
            with pytest.raises(ValueError, match="unsupported export format"):
                await source.export(scope=alice, format="unknown")
            with pytest.raises(ValueError, match="unsupported import format"):
                await target.import_("", format="unknown")

            previous = await source.remember("Prefers pnpm", scope=alice)
            current = await source.replace(previous.record.id, "Prefers bun", scope=alice)
            payload = await source.export(scope=alice, format="ump", include_invalid=False)
            assert await target.import_(payload, format="ump", scope=bob) == 1
            assert not await target.recall(scope=alice)
            record = await target.get(current.record.id, scope=bob)
            assert record.text == "Prefers bun"
            assert record.supersedes == previous.record.id

    asyncio.run(run())


def test_context_runs_calls_and_close_on_worker_threads() -> None:
    class Store(SQLiteStore):
        def close(self) -> None:
            close_threads.append(threading.get_ident())
            super().close()

    close_threads: list[int] = []
    call_threads: list[int] = []
    scope = Scope(user="alice")

    def count_tokens(text: str) -> int:
        call_threads.append(threading.get_ident())
        return len(text)

    async def run() -> None:
        with pytest.raises(RuntimeError, match="stop"):
            async with AsyncMemory(Store(), count_tokens=count_tokens) as memory:
                await memory.remember("Prefers pnpm", scope=scope)
                assert (await memory.recall(scope=scope, max_tokens=0)).truncated
                raise RuntimeError("stop")

    asyncio.run(run())
    assert call_threads and threading.get_ident() not in call_threads
    assert len(close_threads) == 1 and close_threads[0] != threading.get_ident()
