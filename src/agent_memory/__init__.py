"""Framework-neutral long-term memory for LLM agents."""

from importlib import import_module
from typing import TYPE_CHECKING

from .async_memory import AsyncMemory
from .context import build_context, estimate_tokens
from .embed import HashingEmbedder, cosine_similarity
from .exceptions import AgentMemoryError, RecordNotFoundError, RevertError, ScopeError
from .extract import LLMExtractor
from .io import export_records, import_records
from .memory import Memory
from .protocols import Complete, Embedder, Extractor, MemoryStore, Ranker, Reconciler, VectorSearch
from .rank import RecencyRanker, ReciprocalRankFusion
from .reconcile import KeyedReconciler, LLMReconciler
from .stores import InMemoryStore, PostgresStore, RedisStore, SQLiteStore
from .tools import MemoryTools, ToolSpec
from .types import (
    Action,
    CandidateMemory,
    ConsolidationResult,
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
    "CandidateMemory",
    "Complete",
    "ConsolidationResult",
    "Decision",
    "Embedder",
    "Extractor",
    "HashingEmbedder",
    "InMemoryStore",
    "KeyedReconciler",
    "LLMExtractor",
    "LLMReconciler",
    "Memory",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "MemoryTools",
    "PostgresStore",
    "Provenance",
    "Ranker",
    "RecallResult",
    "RecencyRanker",
    "ReciprocalRankFusion",
    "Reconciler",
    "RecordNotFoundError",
    "RedisStore",
    "RememberResult",
    "RevertError",
    "SQLiteStore",
    "Scope",
    "ScopeError",
    "ScoredRecord",
    "ToolSpec",
    "Trust",
    "VectorSearch",
    "Verdict",
    "__version__",
    "build_context",
    "cosine_similarity",
    "estimate_tokens",
    "export_records",
    "import_records",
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
