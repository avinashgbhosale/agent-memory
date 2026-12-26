"""Framework-neutral long-term memory for LLM agents."""

from importlib import import_module
from typing import TYPE_CHECKING

from .async_memory import AsyncMemory
from .context import build_context, estimate_tokens
from .exceptions import AgentMemoryError, RecordNotFoundError, RevertError, ScopeError
from .memory import Memory
from .protocols import MemoryStore, Ranker, Reconciler
from .rank import RecencyRanker
from .reconcile import KeyedReconciler
from .stores import InMemoryStore, SQLiteStore
from .tools import MemoryTools, ToolSpec
from .types import (
    Action,
    Decision,
    MemoryKind,
    MemoryRecord,
    Provenance,
    RecallResult,
    RememberResult,
    Scope,
    ScoredRecord,
    Trust,
    Verdict,
)

if TYPE_CHECKING:
    from .integrations.autogen import AutoGenMemory as AutoGenMemory
    from .integrations.crewai import CrewAIStorageBackend as CrewAIStorageBackend
    from .integrations.langgraph import LangGraphMemoryStore as LangGraphMemoryStore
    from .integrations.langgraph import langgraph_tools as langgraph_tools
    from .integrations.openai_agents import openai_agents_tools as openai_agents_tools

__version__ = "0.1.0"

__all__ = [
    "Action",
    "AgentMemoryError",
    "AsyncMemory",
    "Decision",
    "InMemoryStore",
    "KeyedReconciler",
    "Memory",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "MemoryTools",
    "Provenance",
    "Ranker",
    "RecallResult",
    "RecencyRanker",
    "Reconciler",
    "RecordNotFoundError",
    "RememberResult",
    "RevertError",
    "SQLiteStore",
    "Scope",
    "ScopeError",
    "ScoredRecord",
    "ToolSpec",
    "Trust",
    "Verdict",
    "__version__",
    "build_context",
    "estimate_tokens",
]

_OPTIONAL_EXPORTS = {
    "AutoGenMemory": "autogen",
    "CrewAIStorageBackend": "crewai",
    "LangGraphMemoryStore": "langgraph",
    "langgraph_tools": "langgraph",
    "openai_agents_tools": "openai_agents",
}


def __getattr__(name: str) -> object:
    module = _OPTIONAL_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".integrations.{module}", __name__), name)
