# Research: why agents need memory

Research date: 27 Dec 2026. Claims marked **[read]** come from a source I opened; claims marked **[inference]** are my own conclusions. No memory system was run for this document.

## 1. Conclusion first

The agent-memory space is already crowded with engines (Mem0, Graphiti/Zep, Letta, LangMem, Cognee). A new engine that only extracts facts and searches them would add little.

What is still missing, and worth building, is a small **framework-neutral memory contract with adapters**: one record format, one set of operations, pluggable stores, and thin adapters for each agent framework. It should make three things first-class that current engines mostly leave out: provenance and reversible updates, treating memory as untrusted input, and a built-in evaluation harness.

## 2. Why agents need memory

| Problem | What happens without memory | Source |
| --- | --- | --- |
| Statelessness | Each model call is an independent forward pass; nothing carries over unless it is put back in the prompt | [Procedural Memory Is Not All You Need](https://acm-stag.literatumonline.com/doi/10.1145/3708319.3734172) [read] |
| Finite context | Long histories get truncated or summarised away; accuracy drops as history grows | [LongMemEval](https://arxiv.org/abs/2410.10813) reports a 30% accuracy drop for commercial assistants and long-context models across sustained interactions [read] |
| Repeated failures | Agents loop on the same failed sub-task because past failures are not recorded | [Memory Matters](https://doi.org/10.1609/aaaiss.v2i1.27688) [read] |
| No learning from experience | Errors, successful plans and user corrections are lost at session end | [ACM TOIS survey](https://dl.acm.org/doi/full/10.1145/3748302) [read] |
| Inconsistent state and persona | Behaviour drifts over long horizons | [ACL 2026 Findings survey](https://aclanthology.org/2026.findings-acl.2069.pdf) [read] |
| Cost | Resending the full history every turn is expensive even when it fits | [Datapace roundup](https://datapace.ai/blog/ai-agent-memory-tools-2026): memory tools "win on cost" [read, secondary source] |

Memory is usually split into four kinds:

- **Working / short-term**: the current context window and thread history.
- **Semantic**: durable facts ("user prefers pnpm").
- **Episodic**: what happened, when ("deploy failed on 12 Dec because of X").
- **Procedural**: how to do things (rules, learned prompts, skills).

Storing all kinds in one vector index causes poor retrieval, because an episode can contradict a fact ([Memory Matters](https://doi.org/10.1609/aaaiss.v2i1.27688)) [read].

One caution: memory is not always a win. On LoCoMo, sending the whole conversation reportedly beat every tool in Mem0's own results table, while on the much longer LongMemEval histories Zep's paper reports the reverse ([Datapace](https://datapace.ai/blog/ai-agent-memory-tools-2026)) [read, secondary source; primary tables not checked]. Memory pays off when history exceeds what is practical to resend.

## 3. What exists today

| System | Approach | Who decides what to store | Limits for our goal |
| --- | --- | --- | --- |
| [Mem0](https://github.com/mem0ai/mem0) | LLM-extracted facts in a vector store, plus BM25 and entity matching | Extraction pipeline | A service-style engine with its own model of memory; no decision recorded for conflicts |
| [Graphiti](https://github.com/getzep/graphiti) / Zep | Temporal knowledge graph; facts carry validity windows and are invalidated, not deleted | Extraction + entity resolution | Needs a graph database (Neo4j, FalkorDB, ...); Zep Community Edition is no longer supported |
| [Letta](https://docs.letta.com) (MemGPT) | Memory blocks pinned in the system prompt; the agent edits them with tools | The agent | It is an agent runtime, not a layer to drop into another framework |
| [LangMem](https://langchain-ai.github.io/langmem) | Extraction and consolidation primitives; semantic, episodic, procedural types | Library calls or agent tools | Native fit is LangGraph's store |
| [Cognee](https://github.com/topoteretes/cognee) | Knowledge graph + vector index built from documents; remember / recall / improve / forget | Pipeline | Document-centred, heavier stack |

Rows are from the comparisons at [MasterPrompting](https://masterprompting.net/blog/ai-agent-memory-tools-compared-cognee-mem0-letta-zep), [aiagentmemory.org](https://aiagentmemory.org/articles/llm-memory-comparison/) and [Cognee's own comparison](https://www.cognee.ai/mem0-alternatives) [read as search extracts; vendor repos not opened individually. The "who decides" and "limits" columns are partly my own reading].

Each framework also has its own memory extension point, and they do not match each other:

| Framework | Extension point | Shape |
| --- | --- | --- |
| OpenAI Agents SDK | `Session` protocol | `get_items`, `add_items`, `pop_item`, `clear_session`: conversation history only ([docs](https://openai.github.io/openai-agents-python/ref/memory/)) [read] |
| AutoGen 0.4 | `autogen_core.memory.Memory` | `update_context()` is called before each model call and injects memories ([adapter docs](https://actrone.com/docs/memory/integrations)) [read, third-party docs] |
| CrewAI | `crewai.memory.Memory`, set on the `Crew` | Shared crew memory ([adapter docs](https://loom.clickhouse.com/docs/features/integrations/frameworks)) [read, third-party docs] |
| LangGraph | Checkpointer (thread state) and store (long-term) | Checkpointer keyed by `thread_id` [read, third-party docs]; namespaced long-term store [from prior knowledge, not re-checked] |

Two interchange specs already exist and should be reused rather than reinvented:

- [MIF](https://varun29ankus.github.io/mif-spec/spec.html): a vendor-neutral JSON export format for memories (draft v2.0).
- [UMP](https://universalmemoryprotocol.io/specification/): one record type and six operations, bound to MCP (v0.1).

Both are early drafts by small groups; I found no evidence of wide adoption [inference].

## 4. Gaps worth building for

1. **No shared contract.** Every engine ships its own per-framework adapters, and every framework has a different hook. Switching engine or framework means rewriting the memory integration [inference from section 3].
2. **Unaccountable updates.** A source review of six systems found that none states an error rate for its "is this the same fact?" decision and none can undo a merge from its own store; thresholds are hardcoded constants ([Merge Without Measure](https://arxiv.org/abs/2612.15556)) [read: abstract and introduction].
3. **Memory is an attack surface.** The MINJA attack poisons a shared memory bank using only normal user queries, then redirects other users' requests ([NeurIPS 2025](https://arxiv.org/abs/2503.03704)) [read]. It depends on memory being shared across users.
4. **Benchmarks are not reliable enough to pick a winner.** Re-grading published answers showed the grading prompt explains 91% of accuracy variance on LoCoMo and 76% on LongMemEval-S; the LoCoMo leader among products stays first in 1 of 15 judge configurations ([Who wins depends on who judges](https://vbcherepanov.com/papers/who-wins-depends-on-who-judges.pdf)) [read: abstract]. Teams need to measure on their own data.
5. **Scale behaviour is untested.** Reliability drops 16 to 20 points for one system as irrelevant sessions accumulate ([scale-conditioned evaluation](https://arxiv.org/html/2605.07313)) [read: abstract].

## 5. What this led to

The design that came out of this research is described in the [concepts](concepts/records-and-scopes.md) pages, and the build order in the [roadmap](roadmap.md).
