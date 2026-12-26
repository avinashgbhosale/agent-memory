# Import and export

Use native JSONL for full record fidelity, or a portable JSON format when
exchanging supported fields with another tool.

```python
from pathlib import Path

from agent_memory import Memory, Scope, SQLiteStore

scope = Scope(user="alice")
with Memory() as source:
    source.remember("I prefer pnpm", scope=scope, key="packages")
    source.remember("I now prefer bun", scope=scope, key="packages")
    Path("backup.jsonl").write_text(source.export(scope=scope), encoding="utf-8")

with Memory(SQLiteStore("restored.db")) as target:
    target.import_(Path("backup.jsonl").read_text(encoding="utf-8"))
    record = target.recall("packages", scope=scope).records[0]
    print([version.text for version in target.history(record.id, scope=scope)])
```

Export uses recall's scope visibility rules, not the broader rules of
`forget_all`. Invalid records are included by default; setting
`include_invalid=False` can leave links pointing to missing records.
Import writes by ID without reconciliation or audit entries. IDs may
replace records in the same scope but not in another one. Pass `scope=`
to replace all imported scopes; otherwise each record needs a usable scope.
Import rejects cyclic or cross-scope history links. Use trusted snapshots
and restrict access to the files: they contain unredacted record contents
and may contain retired values. Audit logs are not part of any format.

## Native JSONL (version 1)

One UTF-8 JSON object per line, with `format_version: 1` and the
[record fields](../reference/types.md): `id`, `text`, `scope`, `kind`, `trust`,
`key`, `data`, `provenance`, `created_at`, `valid_from`, `invalid_at`,
`supersedes`, `superseded_by`, `last_used_at` and `use_count`. Timestamps
use ISO 8601 with an offset; absent optional values are null.
`provenance.sources` is an array and `data` holds a JSON object.

## MIF 2.0 (draft)

Select `format="mif"` for a JSON document based on the published
[Memory Interchange Format specification](https://varun29ankus.github.io/mif-spec/spec.html).
The document includes a SHA-256 checksum of the canonical memories array
(UTF-8, sorted object keys, no insignificant whitespace). Import verifies
the checksum when supplied; it is not a signature.

| MIF | Native mapping |
| --- | --- |
| `id`, `content`, `parent_id` | Record ID in UUID v4 spelling, text, predecessor reference. Non-v4 IDs get a v4 wire ID; the extension preserves the originals. |
| `external_id`, `memory_type` | Key and kind. Unknown types use semantic locally and retain the original type in `data["mif.memory_type"]`. |
| `created_at`, `valid_from`, `valid_until` | Creation, start of validity, end of validity. |
| `user_id`, `agent_id`, `namespace`, `source.session_id` | User, agent, tenant and session. A missing user falls back to `export_meta.user_id`. |
| `source.source_type`, `source.trust_level` | Origin and trust, defaulting to external when not recognized. |
| `metadata.agent_memory` | Exact scope, original IDs and links, kind, data, provenance and usage counters. Other readers may ignore this metadata. |

Tags, entities, embeddings, vendor extensions and knowledge graphs are not
imported. For an unscoped MIF record, pass an explicit import scope.

## UMP 1.0 JSON records

Select `format="ump"` for the JSON portion of the
[Universal Memory Protocol 1.0 file binding](https://github.com/edihasaj/universal-memory-protocol/blob/main/SPEC.md#43-file--export-binding-l0).
Export is newline-delimited JSON; import also accepts a JSON array. The
1.0 specification uses nested `scope`, `time` and `lifecycle` fields. Do not
use the older website specification or interpret flat timestamp/status fields
as UMP 1.0.

| UMP | Native mapping |
| --- | --- |
| `id`, `supersedes`, `superseded_by` | `urn:ump:` identifiers and zero or one link in each array. |
| `kind`, `body.text`, `body.structured` | Kind, text and data. |
| `scope.owner`, `scope.project`, `scope.agent`, `scope.session` | User (or closest available scope as an opaque owner), tenant, agent, session. On import, `scope.user` wins over owner if present. |
| `time.created`, `time.observed`, `time.valid_from`, `time.valid_to` | Creation time (also used as observation time on export), validity start and end. Supersession uses the validity window, not a tombstone. |
| `provenance.evidence`, `extensions.agent_memory` | Source references and the additional fields required for native fidelity, including the original IDs and scopes. |

This is a subset of the JSON binding, not a UMP conformance claim.
Markdown, operations/bindings, relations, working and identity kinds, candidate
status and multi-parent history are not supported. A tombstone without an end
time is imported as invalid since its validity start. Only private records
without integrity or consent policies are imported: the library does not
verify UMP signatures, grant sharing permissions or enforce UMP consent.

See the [import and export API reference](../reference/io.md).
