# Changelog

## 0.2.0

Roadmap phases 2 and 3, and most of phase 4.

- Semantic recall: `Embedder` protocol, optional `VectorSearch` store capability, dependency-free `HashingEmbedder`, `ReciprocalRankFusion` and `Memory.reindex`.
- Learning from conversations: `Memory.observe` with any `Extractor`, `LLMExtractor`, `LLMReconciler` for unkeyed contradictions, and `Memory.consolidate` to merge duplicates and retire unused memories (revertible).
- `AsyncMemory` with the same methods as `Memory`.
- Framework-neutral tools (`memory_search`, `memory_save`, `memory_forget`, `memory_history`) bound to an application-chosen scope.
- Integrations for LangGraph, AutoGen, CrewAI and the OpenAI Agents SDK, and an MCP stdio server (`agent-memory-mcp`), each behind an optional extra.
- `agent-memory eval` with recall@k, MRR, stale-fact rate, tokens and latency, plus a LongMemEval runner.
- Import and export as native JSONL, MIF 2.0 and UMP 1.0 (`Memory.export`, `Memory.import_`).
- `PostgresStore` and `RedisStore` (keyword search).

## 0.1.0

First release (roadmap phase 1).

- `Memory` with `remember`, `replace`, `recall`, `get`, `history`, `revert`, `forget`, `forget_all` and `decisions`.
- `MemoryRecord` with scope, kind, trust, key, provenance and validity window.
- Deterministic reconciliation: duplicates are no-ops, a repeated key supersedes.
- `InMemoryStore` and `SQLiteStore` (FTS5 keyword search).
- Recall ranking by keyword relevance and recency, with a token-budgeted context block.
