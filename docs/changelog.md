# Changelog

## 0.1.0

First release (roadmap phase 1).

- `Memory` with `remember`, `replace`, `recall`, `get`, `history`, `revert`, `forget`, `forget_all` and `decisions`.
- `MemoryRecord` with scope, kind, trust, key, provenance and validity window.
- Deterministic reconciliation: duplicates are no-ops, a repeated key supersedes.
- `InMemoryStore` and `SQLiteStore` (FTS5 keyword search).
- Recall ranking by keyword relevance and recency, with a token-budgeted context block.
