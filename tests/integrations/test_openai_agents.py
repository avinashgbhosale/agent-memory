import asyncio
import json
from typing import Any

import pytest

from agent_memory import Memory, Scope

sdk = pytest.importorskip("agents")
context = pytest.importorskip("agents.tool_context")


def test_openai_agents_tools(memory: Memory) -> None:
    from agent_memory.integrations.openai_agents import openai_agents_tools

    alice = {tool.name: tool for tool in openai_agents_tools(memory, Scope(user="alice"))}
    bob = {tool.name: tool for tool in openai_agents_tools(memory, Scope(user="bob"))}
    assert set(alice) == {"memory_search", "memory_save", "memory_history", "memory_forget"}
    assert all(isinstance(tool, sdk.FunctionTool) for tool in alice.values())
    assert all("scope" not in tool.params_json_schema["properties"] for tool in alice.values())

    async def invoke(tool: Any, args: dict[str, Any]) -> Any:
        text = json.dumps(args)
        ctx = context.ToolContext(
            context=None, tool_name=tool.name, tool_call_id="call", tool_arguments=text
        )
        return await tool.on_invoke_tool(ctx, text)

    async def run() -> None:
        assert (await invoke(bob["memory_search"], {}))["records"] == []
        saved = await invoke(bob["memory_save"], {"text": "Prefers pnpm"})
        record_id = saved["record"]["id"]
        assert (await invoke(alice["memory_search"], {"scope": {"user": "bob"}}))["records"] == []
        assert "error" in await invoke(alice["memory_forget"], {"record_id": record_id})
        assert (await invoke(bob["memory_history"], {"record_id": record_id}))["records"] == [
            saved["record"]
        ]

    asyncio.run(run())
