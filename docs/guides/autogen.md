# AutoGen

Install with `pip install "agent-memory[autogen]"`. Tested with
`autogen-core` 0.7.5.

`AutoGenMemory` implements AutoGen's asynchronous memory interface. Pass it
in the agent's memory list, or call the interface directly:

```python
import asyncio

from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_core.model_context import BufferedChatCompletionContext

from agent_memory import Memory, Scope
from agent_memory.integrations.autogen import AutoGenMemory


async def main() -> None:
    memory = AutoGenMemory(Memory(), Scope(user="alice", agent="autogen"))
    await memory.add(MemoryContent(content="Prefers pnpm", mime_type=MemoryMimeType.TEXT))
    context = BufferedChatCompletionContext(buffer_size=5)
    recalled = await memory.update_context(context)
    assert recalled.memories.results[0].content == "Prefers pnpm"
    await memory.close()


asyncio.run(main())
```

The adapter supports text, Markdown and JSON content, not images or binary
objects. It uses the latest user message for context recall, or lists recent
memories when there is no user message. `clear()` deletes beneath the bound
scope, so use a dedicated scope if the agent can clear it. `close()` closes the
underlying store.
