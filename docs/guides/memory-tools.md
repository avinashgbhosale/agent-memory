# Framework-neutral memory tools

`MemoryTools` exposes search, save, forget, and history to any tool-calling
loop. Bind the tools to a [scope](../concepts/records-and-scopes.md) derived
from your authenticated session. Neither the tool schemas nor the handlers
accept a scope from the model.

```python
from agent_memory import Memory, MemoryTools, Scope

tools = MemoryTools(Memory(), Scope(user="alice"), default_max_tokens=200)
schemas = tools.schemas()  # Adapt these to your framework's tool format.

# Dispatch calls from the model after validating the arguments against the schema.
saved = tools.call("memory_save", {"text": "Prefers pnpm", "key": "package_manager"})
found = tools.call("memory_search", {"query": "pnpm"})
print(found["context"])
assert found["records"][0]["id"] == saved["record"]["id"]
```

- `memory_search` returns structured records and a formatted context block.
  The token budget applies only to the context, not the structured records.
- `memory_save` marks writes as `agent_inferred` by default. Use a stable key
  to update a fact and preserve its history.
- `memory_history` returns all versions of a record, oldest first.
- `memory_forget` permanently deletes all versions of a record. Expose this
  tool only when the calling application should allow deletion.

History and forget return the same error for missing and out-of-scope records.
Search retains the usual visibility rules: a user-level memory is visible to
that user's agents and sessions. Use `specs()` if you need the bound Python
handlers as well as their schemas.
