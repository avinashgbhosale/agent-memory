# Getting started

## Install

```bash
pip install git+https://github.com/avinashgbhosale/agent-memory
```

Python 3.10 or newer. The core has no dependencies beyond the standard library.

## Create a memory

```python
from agent_memory import Memory, Scope, SQLiteStore

memory = Memory(SQLiteStore("memory.db"))  # durable, one file
# memory = Memory()                         # in process, nothing persisted
```

## Say who the memory belongs to

Every call takes a `Scope`. Use the ids your application already has.

```python
alice = Scope(user="alice")
alice_in_chat = Scope(user="alice", session="chat-42")
```

A memory stored under `alice` is visible in all of her sessions. A memory stored under `alice_in_chat` is visible only in that session. See [Records and scopes](concepts/records-and-scopes.md).

## Remember

```python
memory.remember("Prefers pnpm over npm", scope=alice, key="pref.package_manager")
memory.remember("Deploy failed on 12 Dec: missing DATABASE_URL", scope=alice, kind="episodic")
memory.remember("Always run tests before pushing", scope=alice, kind="procedural")
```

- `kind` is `semantic` (a fact, the default), `episodic` (an event) or `procedural` (how to do something).
- `key` is an optional stable name. Writing the same key again replaces the old value.
- `trust` records where it came from: `user_stated` (default), `agent_inferred`, `tool_output` or `external`.

`remember` returns what it did:

```python
result = memory.remember("Prefers bun over pnpm", scope=alice, key="pref.package_manager")
result.action  # Action.SUPERSEDE
result.record  # the new record
result.previous  # the record it replaced
```

## Recall

```python
recalled = memory.recall("which package manager?", scope=alice, limit=5, max_tokens=300)

recalled.records  # the matching records, best first
recalled.context  # a text block to place in your prompt
```

An empty query returns the most recent memories. See [Recall](concepts/recall.md).

## Look at the history and undo

```python
for version in memory.history(result.record.id, scope=alice):
    print(version.valid_from, version.text, version.is_current)

memory.revert(result.record.id, scope=alice)  # pnpm is current again
```

## Forget

```python
memory.forget(result.record.id, scope=alice)  # this memory and all its versions
memory.forget_all(scope=alice)  # everything stored for alice
```

## Close

```python
memory.close()
```

`Memory` is also a context manager: `with Memory(SQLiteStore("memory.db")) as memory: ...`.
