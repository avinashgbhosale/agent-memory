# Storage

A store saves, filters and searches records. `Memory` takes one in its constructor.

| Store | Persistence | Use it for |
| --- | --- | --- |
| `InMemoryStore` | None | Tests, scripts, short-lived agents |
| `SQLiteStore` | One file | Single-process applications, desktop and CLI agents, prototypes |
| `PostgresStore` | Postgres | Durable server storage for applications with many concurrent writers |
| `RedisStore` | Depends on server settings | Applications already running Redis or Redis Stack |

You can also [write your own store](custom-store.md).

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

Several processes can open the same file, but writes take a file lock, so this suits low write rates. For many concurrent writers, use a server database.

The tables are created on first use. The schema may change before version 1.0 without a migration.

## PostgresStore

```bash
pip install "agent-memory[postgres]"
```

```python
import os

from agent_memory import Memory, PostgresStore, Scope

store = PostgresStore(os.environ["AGENT_MEMORY_POSTGRES_URL"])
try:
    memory = Memory(store)
    scope = Scope(user="alice")
    memory.remember("Prefers pnpm", scope=scope, key="pref.package_manager")
    print(memory.recall("package manager", scope=scope).records)
finally:
    store.close()
```

- Set the connection URL, for example `postgresql://memory@localhost:5432/memory`. For remote servers, configure TLS and provide credentials outside the code.
- The first operation creates the tables and records their schema version. The database role needs permission to create the schema, or to create tables in a pre-provisioned schema. Use `schema="my_app"` to keep applications separate.
- Search uses the built-in Postgres text-search engine and a GIN index; no database extension is required.
- Threads share a psycopg connection pool. Tune its size with `min_size` and `max_size`. Create a separate store after starting each process.

## RedisStore

```bash
pip install "agent-memory[redis]"
```

```python
import os

from agent_memory import Memory, RedisStore, Scope

store = RedisStore(os.environ["AGENT_MEMORY_REDIS_URL"], prefix="my_app")
try:
    memory = Memory(store)
    scope = Scope(user="alice")
    memory.remember("Prefers pnpm", scope=scope, key="pref.package_manager")
    print(memory.recall("package manager", scope=scope).records)
finally:
    store.close()
```

- Use a standalone Redis 6.2+ server (not Redis Cluster). Set a URL such as `redis://localhost:6379/0`; use `rediss://` for TLS. Use database 0 for Redis Stack search and a unique key prefix per application. The schema version is recorded at `<prefix>:schema_version` on first use.
- Redis Stack provides RediSearch. The store creates an index on first use; the Redis account needs access to the search commands. If the search commands are not installed, the store automatically intersects keyword sets with visible scope sets on the server. Set `use_redisearch=False` to use that fallback explicitly, or `True` to require RediSearch. Both paths rank by matched word occurrences.
- Threads share the redis-py connection pool. Redis scripts update membership indexes and record hashes atomically. Do not modify or expire this store's keys outside the library. Use a no-eviction policy and configure AOF or snapshots if the data must survive a server restart.

Both server stores remove deleted records from live searches and indexes. Database storage, transaction logs, replicas and backups may retain copies; configure retention separately. Decision logs are retained.
