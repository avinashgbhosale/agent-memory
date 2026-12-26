from __future__ import annotations

import asyncio
import inspect
import threading

import pytest

from agent_memory import Action, AsyncMemory, Memory, RecordNotFoundError, Scope, SQLiteStore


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
