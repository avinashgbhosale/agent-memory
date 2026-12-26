# CrewAI

Install with `pip install "agent-memory[crewai]"`. Tested with CrewAI 1.15.55
and its unified memory storage interface.

`CrewAIStorageBackend` can be passed to CrewAI's `Memory(storage=...)`;
pass that memory to `Crew(memory=...)` or `Agent(memory=...)`. CrewAI's own
embedding and extraction settings still control what happens above the storage
layer. This example tests the storage layer with a supplied vector:

```python
from crewai.memory import Memory as CrewMemory
from crewai.memory import MemoryRecord

from agent_memory import Memory, Scope
from agent_memory.integrations.crewai import CrewAIStorageBackend

backend = CrewAIStorageBackend(Memory(), Scope(user="alice"))
crew_memory = CrewMemory(storage=backend)
backend.save([MemoryRecord(content="Prefers pnpm", scope="/tools", embedding=[1.0, 0.0])])
matches = backend.search([1.0, 0.0], scope_prefix="/tools")
assert matches[0][0].content == "Prefers pnpm"
crew_memory.close()
```

CrewAI scope paths are local to the bound application scope. Search compares
supplied embeddings by cosine similarity; it scans the scoped records and
does not require a vector database.
