# Records and scopes

## The record

Every memory is one `MemoryRecord`.

| Field | Meaning |
| --- | --- |
| `id` | Unique id, generated on write. |
| `text` | The memory itself. |
| `kind` | `semantic`, `episodic` or `procedural`. |
| `scope` | Who it belongs to. |
| `key` | Optional stable name for the fact, such as `pref.package_manager`. |
| `trust` | `user_stated`, `agent_inferred`, `tool_output` or `external`. |
| `data` | Optional JSON-serializable payload. |
| `provenance` | `writer` (who wrote it) and `sources` (ids of the messages it came from). |
| `valid_from`, `invalid_at` | The period during which the fact was current. |
| `supersedes`, `superseded_by` | Links to the previous and next version. |
| `created_at`, `last_used_at`, `use_count` | Bookkeeping. |

Records are immutable. A change is a new record that supersedes the old one; see [Updates, history and undo](updates-and-history.md).

## Kinds

| Kind | Use it for | Example |
| --- | --- | --- |
| `semantic` | Durable facts | "Prefers pnpm over npm" |
| `episodic` | Things that happened | "Deploy failed on 12 Dec: missing DATABASE_URL" |
| `procedural` | How to do something | "Always run tests before pushing" |

Kinds are kept apart on write: the same text stored as two kinds is two records, and a key only replaces a record of the same kind. On recall you can ask for some kinds only.

## Scope

A `Scope` has four optional fields: `tenant`, `user`, `agent` and `session`. At least one must be set.

The fields do two different jobs.

**`tenant` and `user` isolate.** A reader only ever sees records whose tenant and user are equal to its own. There is no wildcard.

**`agent` and `session` narrow.** A record stored without an agent is visible to all of that user's agents; a record stored for one agent is visible only to it. The same holds for sessions.

| Record stored under | Reader `user=alice, session=s1` | Reader `user=alice, session=s2` | Reader `user=bob` |
| --- | --- | --- | --- |
| `user=alice` | visible | visible | hidden |
| `user=alice, session=s1` | visible | hidden | hidden |
| `tenant=acme, user=alice` | hidden | hidden | hidden |

So the usual pattern is:

- Store lasting facts under `Scope(user=...)`.
- Store working notes under `Scope(user=..., session=...)`.
- Read with the full scope of the current conversation; you get both.

Operations that take a record id (`get`, `replace`, `history`, `revert`, `forget`) also take a scope, and raise `RecordNotFoundError` if the record is not visible from it. A wrong scope and a missing record look the same on purpose.

## Shared memories

A record stored with only a tenant, such as `Scope(tenant="acme")`, is visible only to readers that also have no user set. To give users shared knowledge, recall twice (once with the user's scope, once with the tenant scope) and combine the results. Shared writable memory is what memory-poisoning attacks rely on, so it is never implicit; see [Safety](safety.md).
