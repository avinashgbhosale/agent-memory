# Writing a custom store

A store is any object with the methods of the [`MemoryStore`](../reference/protocols.md) protocol. You do not inherit from anything.

```python
from agent_memory import Memory

memory = Memory(MyStore())
```

## Methods

| Method | Must do |
| --- | --- |
| `put(record)` | Insert, or replace the record with the same id. |
| `get(record_id)` | Return the record or `None`. No scope check; `Memory` does it. |
| `query(scope, ...)` | Return records matching the filters, newest first. |
| `search(scope, text, ...)` | Return `ScoredRecord`s matching by keyword, best first, scores above zero. |
| `successors(record_id)` | Return records whose `supersedes` equals the id. |
| `touch(record_ids, at)` | Set `last_used_at` and add one to `use_count`. |
| `delete(record_ids)` | Delete permanently; return the count removed. |
| `delete_scope(scope)` | Delete every record that `scope.contains(record.scope)`; return their ids. |
| `append_decision(decision)` | Append to the log. |
| `decisions(scope, ...)` | Return log entries visible from the scope, oldest first. When filtered by id, match either `record_id` or `related_id`. |
| `close()` | Release resources. |

## Rules a store must follow

**Scope.** `query` and `search` return a record only when `scope.can_see(record.scope)` is true; with `exact_scope=True`, only when `record.scope == scope`. `decisions` uses `scope.can_see(decision.scope)`. This is the isolation guarantee, so apply it in the database query, not afterwards.

**Time.** With `as_of`, return records where `record.valid_at(as_of)`. Without it, return only records whose `invalid_at` is `None`, unless `include_invalid` is set.

**Filters.** `kinds` and `trusts` are `None` (no filter) or a collection; an empty collection matches nothing. `key` and `fingerprint` are exact matches; `record.fingerprint` gives the value to store.

**Search.** Match on the words of both `text` and `key`. Treat the query as plain words: never pass it to your engine as query syntax.

**Fidelity.** A record read back must equal the record that was put, including datetimes to the microsecond and in UTC.

**Deletion.** Remove the text from every index, not only the main table.

## Testing your store

The test suite runs every behaviour test against each built-in store through one fixture. Copy `tests/` from the repository, add your store to the `store` fixture in `conftest.py`, and run `pytest`. A store that passes behaves the same as the built-in ones.

`InMemoryStore` is about 150 lines and is the easiest reference to read.
