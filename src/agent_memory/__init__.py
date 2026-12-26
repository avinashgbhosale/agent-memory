"""Framework-neutral long-term memory for LLM agents."""

from .context import build_context, estimate_tokens
from .exceptions import AgentMemoryError, RecordNotFoundError, RevertError, ScopeError
from .extract import LLMExtractor
from .memory import Memory
from .protocols import Complete, Extractor, MemoryStore, Ranker, Reconciler
from .rank import RecencyRanker
from .reconcile import KeyedReconciler, LLMReconciler
from .stores import InMemoryStore, SQLiteStore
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

__version__ = "0.1.0"

__all__ = [
    "Action",
    "AgentMemoryError",
    "CandidateMemory",
    "Complete",
    "ConsolidationResult",
    "Decision",
    "Extractor",
    "InMemoryStore",
    "KeyedReconciler",
    "LLMExtractor",
    "LLMReconciler",
    "Memory",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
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
    "Trust",
    "Verdict",
    "__version__",
    "build_context",
    "estimate_tokens",
]
