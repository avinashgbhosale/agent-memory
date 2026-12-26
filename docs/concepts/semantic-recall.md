# Semantic recall

Pass an embedder to `Memory` to search by vector similarity as well as by keyword. A
model trained for retrieval can find paraphrases that share no words with the original.
The built-in `HashingEmbedder` is a small offline baseline: it matches word and character
patterns, not meaning.

```python
from agent_memory import HashingEmbedder, Memory, ReciprocalRankFusion, Scope

scope = Scope(user="alice")
memory = Memory(
    embedder=HashingEmbedder(),
    ranker=ReciprocalRankFusion(vector_weight=1.5),
)
memory.remember("marathons", scope=scope)
assert memory.recall("marathon", scope=scope).records[0].text == "marathons"
```

`Memory` embeds a new record's text and key on write and embeds non-empty queries on
recall. Scope, kind, trust and `as_of` apply to both search paths. An empty query still
returns recent records without calling the embedder.

With an embedder and a vector-capable store, the default ranker is `ReciprocalRankFusion`.
Each candidate gets `weight / (k + rank)` for each list where it appears, with ranks
starting at one. The lists are keyword matches, positive cosine matches, and their union
ordered by `valid_from` (newest first). Recency orders candidates but does not add unrelated
records. Scores combine ranks rather than raw BM25 and cosine values. An explicit custom
`Ranker` receives the fused candidates for further ranking.

## Index existing records

Existing records still participate in keyword search. Use `reindex` to add or rebuild their
vectors in batches. It operates on exactly the given stored scope; run it separately for
any additional scopes. Index historical versions too if you use point-in-time recall.

```python
from agent_memory import HashingEmbedder, InMemoryStore, Memory, Scope

store = InMemoryStore()
scope = Scope(user="alice")
Memory(store).remember("marathons", scope=scope)

memory = Memory(store, embedder=HashingEmbedder())
assert memory.reindex(scope=scope, include_invalid=True, batch_size=32) == 1
assert memory.recall("marathon", scope=scope).records[0].text == "marathons"
```

Use the same model and settings for writes and queries. If you change models or
dimensions, reindex the affected scopes before relying on vector recall again.

## Use a model

Provide an object with an `embed` method or pass a function directly. It takes a
`Sequence[str]` and returns one sequence of floats per input, in input order. These
examples use SDKs installed in your own application, not dependencies of this library.
If you use a hosted provider, remember that it receives the record text, keys and queries.

### OpenAI

Install `openai` and configure the SDK's credentials.

```python
from agent_memory import Memory
from openai import OpenAI

client = OpenAI()


def embed(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=list(texts))
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


memory = Memory(embedder=embed)
```

### Sentence Transformers

Install `sentence-transformers`. The model is downloaded the first time it is loaded.

```python
from agent_memory import Memory
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
memory = Memory(embedder=lambda texts: model.encode(list(texts)).tolist())
```

### Ollama

Install `ollama`, start the local Ollama server, and run `ollama pull nomic-embed-text`.

```python
from agent_memory import Memory
from ollama import Client

client = Client()
memory = Memory(
    embedder=lambda texts: client.embed(model="nomic-embed-text", input=list(texts)).embeddings
)
```

## Store support

`InMemoryStore` and `SQLiteStore` both implement the optional
[`VectorSearch` protocol](../reference/protocols.md) and compare vectors with a linear cosine scan
over the matching scope and filters. SQLite persists vectors in the database. Both stores
delete vectors when the corresponding records are forgotten. A custom store that only
implements `MemoryStore` still works: recall stays keyword-only and the embedder is not called.
