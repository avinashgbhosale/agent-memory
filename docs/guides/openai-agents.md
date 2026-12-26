# OpenAI Agents SDK

Install with `pip install "agent-memory[openai-agents]"`. Tested with
`openai-agents` 0.20.0.

Pass the tools to `Agent(tools=...)`. The application binds the scope once;
the model only supplies tool arguments. This example invokes a tool directly,
without a model call:

```python
import asyncio

from agents.tool_context import ToolContext

from agent_memory import Memory, Scope
from agent_memory.integrations.openai_agents import openai_agents_tools


async def main() -> None:
    tools = {tool.name: tool for tool in openai_agents_tools(Memory(), Scope(user="alice"))}
    tool = tools["memory_save"]
    arguments = '{"text": "Prefers pnpm"}'
    context = ToolContext(
        context=None, tool_name=tool.name, tool_call_id="example", tool_arguments=arguments
    )
    output = await tool.on_invoke_tool(context, arguments)
    assert output["record"]["text"] == "Prefers pnpm"


asyncio.run(main())
```

These tools provide long-term recall, not conversation turn storage. Use an
SDK session such as `SQLiteSession` if you also need ordered conversation
history.
