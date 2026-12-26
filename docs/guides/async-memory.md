# Async memory

Use `AsyncMemory` when an agent runs on an asyncio event loop. Its methods take
the same arguments and return the same results as [Memory](../reference/memory.md)
once awaited. No optional extra is needed.

```python
import asyncio

from agent_memory import AsyncMemory, Scope


async def main() -> None:
    scope = Scope(user="alice")
    async with AsyncMemory() as memory:
        await memory.remember("Prefers pnpm", scope=scope, key="package_manager")
        result = await memory.recall("pnpm", scope=scope)
        print(result.context)


asyncio.run(main())
```

Pass an existing `Memory` to wrap it, or pass a store such as
`SQLiteStore("memory.db")` to construct a new `Memory`. Closing the wrapper
(including when leaving `async with`) closes the underlying store.

Operations run on worker threads. Custom stores, reconcilers, rankers,
extractors, embedders, and other callbacks must support that. Await dependent
operations in order; canceling an await does not stop an operation already
running in a worker.
