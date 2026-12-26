"""Framework-neutral long-term memory for LLM agents."""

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
