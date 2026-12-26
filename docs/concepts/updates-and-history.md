# Updates, history and undo

## What happens on a write

When you call `remember`, the reconciler compares the new memory with the current records in the same scope and kind, and rules one of three ways.

| Situation | Action | Result |
| --- | --- | --- |
| Same text already stored (ignoring case and spacing) | `noop` | Nothing is written; the existing record is returned. |
| Same `key` as a current record, different text | `supersede` | The new record is written; the old one is marked invalid and linked to it. |
| Anything else | `add` | The new record is written. |

The default reconciler is deterministic and makes no model calls. Without a key, two differently worded versions of a fact are two records. Give facts that can change a key, or call `replace` with the id of the record to replace.

```python
old = memory.remember("Works at Acme", scope=alice).record
memory.replace(old.id, "Works at Globex", scope=alice)
```

## Supersession

A superseded record is not deleted or edited. It keeps its text and gets:

- `invalid_at`: the moment the new value took over.
- `superseded_by`: the id of the new record.

The new record's `supersedes` points back. Normal recall returns only current records.

## History

```python
for version in memory.history(record_id, scope=alice):
    print(version.valid_from, version.invalid_at, version.text)
```

`history` accepts the id of any version and returns all of them, oldest first, including versions that were reverted.

## Recall at a point in time

```python
from datetime import datetime, timezone

memory.recall("package manager", scope=alice, as_of=datetime(2026, 6, 1, tzinfo=timezone.utc))
```

`as_of` returns the records that were valid at that moment. Datetimes must be timezone-aware.

## Undo

```python
restored = memory.revert(record_id, scope=alice)
```

`revert` takes the current version of a memory, marks it invalid and makes its predecessor current again. The reverted version stays in the history. It raises `RevertError` if the record is not the current version or did not supersede anything.

For [consolidation](../guides/learning-from-conversations.md), revert the merge's id
to restore all its predecessors, or revert a retired record's id to make it
current again. After a revert, a restored record is treated as having been valid
throughout, so `as_of` queries for the reverted period return the restored value.

## The decision log

Every write, revert and forget appends an entry.

```python
for entry in memory.decisions(scope=alice):
    print(entry.at, entry.action.value, entry.record_id, entry.related_id, entry.reason)
```

Entries hold ids and a reason, not the records themselves. Keep memory text out
of custom reasons, which remain in the log after a memory is forgotten.

## Forget

```python
memory.forget(record_id, scope=alice, reason="user request")
memory.forget_all(scope=alice)
```

`forget` permanently deletes a memory together with every earlier and later version of it. `forget_all` deletes everything inside a scope: with only a user set it removes all of that user's memories, including session ones; with a session set it removes only that session's.

Forgetting cannot be undone.
