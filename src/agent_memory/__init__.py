"""Framework-neutral long-term memory for LLM agents."""

from .context import build_context, estimate_tokens
from .exceptions import AgentMemoryError, RecordNotFoundError, RevertError, ScopeError
from .memory import Memory
from .protocols import MemoryStore, Ranker, Reconciler
from .rank import RecencyRanker
from .reconcile import KeyedReconciler
from .stores import InMemoryStore, PostgresStore, RedisStore, SQLiteStore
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

__version__ = "0.1.0"

__all__ = [
    "Action",
    "AgentMemoryError",
    "Decision",
    "InMemoryStore",
    "KeyedReconciler",
    "Memory",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "PostgresStore",
    "Provenance",
    "Ranker",
    "RecallResult",
    "RecencyRanker",
    "Reconciler",
    "RecordNotFoundError",
    "RedisStore",
    "RememberResult",
    "RevertError",
    "SQLiteStore",
    "Scope",
    "ScopeError",
    "ScoredRecord",
    "Trust",
    "Verdict",
    "__version__",
    "build_context",
    "estimate_tokens",
]
