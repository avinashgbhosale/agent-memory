"""Fixed-scope tools for the OpenAI Agents SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..memory import Memory
from ..tools import MemoryTools
from ..types import Scope, Trust
from . import _extra_import_error

if TYPE_CHECKING:
    from agents import FunctionTool


def openai_agents_tools(
    memory: Memory,
    scope: Scope,
    *,
    writer: str = "agent",
    default_trust: Trust | str = Trust.AGENT_INFERRED,
    default_max_tokens: int | None = None,
) -> list[FunctionTool]:
    """Build OpenAI Agents SDK tools without exposing scope as an argument.

    Args:
        memory: Memory to expose to the tools.
        scope: Application-selected scope for all tool calls.
        writer: Provenance label for saved memories.
        default_trust: Trust value for saved memories.
        default_max_tokens: Default recall context budget.
    """
    try:
        from agents import function_tool
    except ImportError as exc:
        raise _extra_import_error("openai-agents") from exc

    tools = MemoryTools(
        memory,
        scope,
        writer=writer,
        default_trust=default_trust,
        default_max_tokens=default_max_tokens,
    )
    return [
        function_tool(
            spec.handler,
            name_override=spec.name,
            description_override=spec.description,
            strict_mode=False,
        )
        for spec in tools.specs()
    ]
