# LangGraph and LangChain

Install with `pip install "agent-memory[langgraph]"`. Tested with LangGraph
1.2.25 and `langchain-core` 1.7.7.

Use `LangGraphMemoryStore` as the store when compiling a LangGraph graph.
The store makes namespace and key operations available within one fixed
`Scope`. It supports JSON values, keyword search, and namespace listing.
It does not use an embedding model or support TTL.

```python
from agent_memory import Memory, Scope
from agent_memory.integrations.langgraph import LangGraphMemoryStore, langgraph_tools

memory = Memory()
scope = Scope(user="alice")
store = LangGraphMemoryStore(memory, scope)
store.put(("preferences",), "package-manager", {"text": "Prefers pnpm"})
assert store.get(("preferences",), "package-manager").value["text"] == "Prefers pnpm"
assert store.search(("preferences",), query="pnpm")[0].key == "package-manager"

# Pass these tools to a LangGraph ToolNode or to a LangChain model's bind_tools.
tools = {tool.name: tool for tool in langgraph_tools(memory, scope)}
tools["memory_save"].invoke({"text": "Uses uv for Python projects"})
print(tools["memory_search"].invoke({"query": "uv"})["context"])
```

Derive the scope from your authenticated session. Neither a namespace nor a
tool argument can select a different user.
