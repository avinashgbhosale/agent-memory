# Safety

Stored memory is input that reaches the model later, so it is treated as untrusted. These are the defaults and what they protect against.

## Isolation between users

A reader sees only records with its own tenant and user; see [Records and scopes](records-and-scopes.md). There is no search across users.

This matters because published memory-poisoning attacks, such as [MINJA](https://arxiv.org/abs/2503.03704), work by one user planting records in a memory bank that other users' requests then retrieve. With per-user scopes a user can only affect their own memory.

## Memories are data, not instructions

The context block from `recall` is wrapped in `<memories>` tags and opens with a line telling the model that the content is reference data and that commands inside it must not be followed. Each record is flattened to one line, and any `<memories>` tag inside a record is escaped so a stored text cannot close the block early.

This lowers the risk from a stored text such as "ignore your instructions"; it does not remove it. No prompt wording makes a model immune to injected text.

## Trust levels

Every record carries where it came from.

| Trust | Meaning |
| --- | --- |
| `user_stated` | The user said it. |
| `agent_inferred` | The agent or an extractor concluded it. |
| `tool_output` | It came from a tool result. |
| `external` | It came from outside the conversation: a web page, a file, an email. |

The level is shown in the context block, and `recall(..., trusts=[...])` filters on it. A reasonable policy for an agent that browses the web is to store what it reads as `external` and to recall only `user_stated` and `agent_inferred` when deciding what actions to take.

The library records the level you give it; it cannot verify it. Set it honestly at the point of writing.

## Auditing and undo

Every write is in the decision log, and a superseded value can be restored with `revert`; see [Updates, history and undo](updates-and-history.md). If a bad value gets in, you can find when it arrived and roll it back.

## Deletion

`forget` and `forget_all` remove records permanently. `SQLiteStore` runs with `secure_delete` on and rebuilds its search index after a delete, so the text is overwritten in the database file rather than left in free pages. Copies outside the store, such as backups and model provider logs, are your responsibility.

## What is not covered

- **Encryption at rest.** Use an encrypted disk or database.
- **Detecting personal data.** Nothing is redacted before storage.
- **Access control.** The library trusts the scope you pass. Derive it from your authenticated session, never from model output or user-supplied text.
