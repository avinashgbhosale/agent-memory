# Roadmap

The library is built in four phases. Each phase ends in something usable on its own.

| Phase | Outcome | Status |
| --- | --- | --- |
| 1. Core | A working memory you can call from any Python code | Done (0.1.0) |
| 2. Intelligence | Memories extracted from conversations and found by meaning | Done (0.2.0) |
| 3. Adapters | Drop-in use from the main agent frameworks and over MCP | Done (0.2.0) |
| 4. Evaluation and scale | Measure quality on your own data; server-grade stores; portability | Mostly done (0.2.0) |

## Phase 1: core (done)

- `MemoryRecord` with scope, kind, trust, key, provenance and validity window.
- `Memory`: `remember`, `replace`, `recall`, `get`, `history`, `revert`, `forget`, `forget_all`, `decisions`.
- Deterministic reconciliation: duplicate is a no-op, repeated key supersedes; every decision logged.
- `InMemoryStore` and `SQLiteStore` with keyword search.
- Recall ranked by relevance and recency, returned as a token-budgeted context block.
- Protocols for stores, reconcilers and rankers.
- Documentation site, CI on Python 3.10 to 3.13.

## Phase 2: intelligence (done)

Goal: the agent no longer has to phrase or key memories by hand.

- **Extractor protocol** and `Memory.observe(messages, scope)`: turn conversation turns into candidate memories. An LLM extractor that takes any `complete(prompt) -> str` callable, so no model SDK is required.
- **LLM reconciler**: decide add, supersede or no-op for unkeyed facts ("works at Acme" then "moved to Globex"), with the model's reason in the decision log.
- **Embedder protocol** and vector search in the built-in stores; any `embed(texts) -> vectors` callable works.
- **Fused ranking**: reciprocal rank fusion of keyword, vector and recency results.
- **Async API**: `AsyncMemory` with the same methods.
- **Consolidation**: `consolidate(scope)` to merge near-duplicates and retire memories that are old and never used; every merge logged and revertible.

Done when: a transcript can be passed to `observe`, and a paraphrased question recalls the right memory, with tests using a fake model and a fake embedder.

## Phase 3: adapters (done)

Goal: use the library from an existing agent without writing glue code.

- **Tool definitions**: framework-neutral `memory_search`, `memory_save`, `memory_forget` functions with JSON schemas.
- **LangGraph**: a store implementation and ready-made tools.
- **AutoGen**: an implementation of its `Memory` protocol.
- **CrewAI**: a crew memory implementation.
- **OpenAI Agents SDK**: memory tools. Its `Session` is ordered chat history, not long-term memory, so no `Session` is provided.
- **MCP server**: `python -m agent_memory.mcp`, exposing the same operations to any MCP client.
- Each adapter is an optional extra (`pip install "agent-memory[langgraph]"`) with a pinned version range and its own tests.

Done when: each adapter has a runnable example and a test against the real framework package.

## Phase 4: evaluation and scale (mostly done)

Goal: know whether memory helps on your data, and run it in production.

- **`agent-memory eval`**: replay conversation logs and report recall@k, stale-fact rate (old value returned after an update), tokens injected per turn and latency. A LongMemEval runner with a fixed, published judge prompt.
- **Import and export** in the MIF and UMP interchange formats.
- **Postgres store** (with pgvector) and **Redis store**.
- **Wrappers** that present Mem0 or Graphiti as a `MemoryStore`, for teams that already run one.
- **Redaction hook** called before a write.
- Schema migrations and a 1.0 stability commitment.

Done when: the eval command produces a report from a sample log, and the store test suite passes on Postgres and Redis.

Still open in this phase:

- Vector search in `PostgresStore` (pgvector) and `RedisStore`; both are keyword-only today.
- Mem0 and Graphiti wrappers. Mem0's extraction model does not map cleanly onto exact records, `as_of` queries and the decision log.
- Redaction hook before a write.
- Schema migrations and the 1.0 stability commitment.

## Not planned

- A hosted service.
- A knowledge-graph engine. Validity windows cover "what changed and when"; for multi-hop questions over entities, use a graph engine through a wrapper.
- A TypeScript port, unless there is demand.

The reasoning behind these choices is in the [research notes](research.md).
