# Storage

A store saves, filters and searches records. `Memory` takes one in its constructor.

| Store | Persistence | Use it for |
| --- | --- | --- |
| `InMemoryStore` | None | Tests, scripts, short-lived agents |
| `SQLiteStore` | One file | Single-process applications, desktop and CLI agents, prototypes |

More stores (Postgres, Redis) are on the [roadmap](../roadmap.md). You can also [write your own](custom-store.md).

## InMemoryStore

```python
from agent_memory import InMemoryStore, Memory

memory = Memory(InMemoryStore())  # the same as Memory()
```

Thread-safe. Everything is lost when the process exits. Keyword search scans all visible records, which is fine for thousands of records and slow for millions.

## SQLiteStore

```python
from agent_memory import Memory, SQLiteStore

memory = Memory(SQLiteStore("memory.db"))
```

- Uses the `sqlite3` module from the standard library; SQLite must have FTS5, which the builds shipped with Python on Linux, macOS and Windows normally do.
- Keyword search uses an FTS5 index with BM25 ranking.
- One connection guarded by a lock, so it can be shared between threads of one process.
- `SQLiteStore()` with no path gives a private in-memory database.
- Deleted text is overwritten in the file.

Several processes can open the same file, but writes take a file lock, so this suits low write rates. For many concurrent writers use a server database once a store for one is available.

The tables are created on first use. The schema may change before version 1.0 without a migration.
