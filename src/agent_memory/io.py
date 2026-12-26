"""Portable record snapshots in native JSONL, MIF and UMP."""

from __future__ import annotations

import json
from base64 import b32encode
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from .types import MemoryKind, MemoryRecord, Provenance, Scope, Trust, utcnow

if TYPE_CHECKING:
    from .memory import Memory

_TIMESTAMPS = ("created_at", "valid_from", "invalid_at", "last_used_at")
_MIF_TYPE = "mif.memory_type"
_SOURCE = {
    Trust.USER_STATED: "user",
    Trust.AGENT_INFERRED: "agent",
    Trust.TOOL_OUTPUT: "tool",
    Trust.EXTERNAL: "external",
}


def export_records(
    memory: Memory, *, scope: Scope, format: str = "jsonl", include_invalid: bool = True
) -> str:
    """Serialize all records visible from scope, including history by default."""
    if format not in {"jsonl", "mif", "ump"}:
        raise ValueError(f"unsupported export format: {format!r}")
    records = memory.store.query(scope, include_invalid=include_invalid)
    if format == "mif":
        return _export_mif(records, scope)
    if format == "ump":
        return "".join(_json(_ump(record)) + "\n" for record in records)
    return "".join(_json(_native(record)) + "\n" for record in records)


def import_records(
    memory: Memory, payload: str, *, format: str = "jsonl", scope: Scope | None = None
) -> int:
    """Import records by ID without reconciliation; scope overrides source scopes."""
    if format == "jsonl":
        rows = [_object(json.loads(line)) for line in payload.split("\n") if line.strip()]
    elif format == "mif":
        rows = _read_mif(_object(json.loads(payload)))
    elif format == "ump":
        if payload.lstrip().startswith("["):
            items = json.loads(payload)
        else:
            items = [json.loads(line) for line in payload.split("\n") if line.strip()]
        documents = [_object(item) for item in items]
        ids = {
            _ump_urn(item.get("id")): _ump_extension(item).get("id", item["id"])
            for item in documents
        }
        if len(ids) != len(documents):
            raise ValueError("duplicate UMP record ID")
        rows = [_ump_row(item, ids) for item in documents]
    else:
        raise ValueError(f"unsupported import format: {format!r}")
    records = [_record(row, scope) for row in rows]
    _validate_history(memory, records)
    for record in records:
        memory.store.put(record)
    return len(records)


def _json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _native(record: MemoryRecord) -> dict[str, Any]:
    row = asdict(record)
    row["format_version"] = 1
    for field in _TIMESTAMPS:
        value = getattr(record, field)
        row[field] = value.isoformat() if value is not None else None
    return row


def _object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _optional_string(value: Any, field: str) -> str | None:
    return None if value is None else _string(value, field)


def _datetime(value: Any) -> datetime:
    text = _string(value, "timestamp")
    stamp = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    if stamp.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return stamp


def _record(row: dict[str, Any], scope: Scope | None) -> MemoryRecord:
    if type(row.get("format_version")) is not int or row["format_version"] != 1:
        raise ValueError("expected native format_version 1")
    provenance = _object(row.get("provenance", {}))
    sources = provenance.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(source, str) for source in sources):
        raise ValueError("provenance.sources must be a list of strings")
    writer = provenance.get("writer", "caller")
    key = row.get("key")
    count = row.get("use_count", 0)
    text = row.get("text")
    if not isinstance(text, str) or not isinstance(writer, str):
        raise ValueError("text and provenance.writer must be strings")
    if key is not None and not isinstance(key, str):
        raise ValueError("key must be a string or null")
    if type(count) is not int or count < 0:
        raise ValueError("use_count must be a non-negative integer")
    created = _datetime(row.get("created_at"))
    valid_from = row.get("valid_from", row.get("created_at"))
    invalid_at, last_used_at = row.get("invalid_at"), row.get("last_used_at")
    data = _object(row.get("data", {}))
    _json(data)
    return MemoryRecord(
        id=_string(row.get("id"), "id"),
        text=text,
        scope=scope if scope is not None else Scope(**_object(row.get("scope", {}))),
        kind=MemoryKind(row.get("kind", "semantic")),
        trust=Trust(row.get("trust", "user_stated")),
        key=key,
        data=data,
        provenance=Provenance(writer, tuple(sources)),
        created_at=created,
        valid_from=_datetime(valid_from),
        invalid_at=None if invalid_at is None else _datetime(invalid_at),
        supersedes=_optional_string(row.get("supersedes"), "supersedes"),
        superseded_by=_optional_string(row.get("superseded_by"), "superseded_by"),
        last_used_at=None if last_used_at is None else _datetime(last_used_at),
        use_count=count,
    )


def _validate_history(memory: Memory, records: list[MemoryRecord]) -> None:
    incoming = {record.id: record for record in records}
    if len(incoming) != len(records):
        raise ValueError("duplicate record ID in import")
    checked: set[str] = set()
    for record in records:
        existing = memory.store.get(record.id)
        if existing is not None and existing.scope != record.scope:
            raise ValueError("cannot replace a record in a different scope")
        children = memory.store.successors(record.id)
        if any(child.scope != record.scope for child in children):
            raise ValueError("history links must stay in one scope")
        if record.superseded_by is not None:
            successor = incoming.get(record.superseded_by) or memory.store.get(record.superseded_by)
            if successor is not None and successor.scope != record.scope:
                raise ValueError("history links must stay in one scope")
        chain: set[str] = set()
        parent: MemoryRecord | None = record
        while parent is not None and parent.id not in checked:
            if parent.id in chain:
                raise ValueError("cycle in supersedes links")
            chain.add(parent.id)
            if parent.supersedes is None:
                break
            parent = incoming.get(parent.supersedes) or memory.store.get(parent.supersedes)
            if parent is not None and parent.scope != record.scope:
                raise ValueError("history links must stay in one scope")
        checked.update(chain)


def _mif_id(value: str) -> str:
    try:
        identifier = UUID(value)
    except ValueError:
        return str(uuid4())
    return str(identifier if identifier.version == 4 else uuid4())


def _checksum(memories: list[Any]) -> str:
    return "sha256:" + sha256(_json(memories).encode("utf-8")).hexdigest()


def _export_mif(records: list[MemoryRecord], scope: Scope) -> str:
    from . import __version__

    ids = {record.id: _mif_id(record.id) for record in records}
    memories = []
    for record in records:
        if record.supersedes is not None and record.supersedes not in ids:
            ids[record.supersedes] = _mif_id(record.supersedes)
        native = _native(record)
        memory_type = record.data.get(_MIF_TYPE)
        if not isinstance(memory_type, str) or record.kind is not MemoryKind.SEMANTIC:
            memory_type = record.kind.value
        row: dict[str, Any] = {
            "id": ids[record.id],
            "content": record.text,
            "memory_type": memory_type,
            "created_at": native["created_at"],
            "valid_from": native["valid_from"],
            "valid_until": native["invalid_at"],
            "user_id": record.scope.user,
            "agent_id": record.scope.agent,
            "namespace": record.scope.tenant,
            "parent_id": ids.get(record.supersedes) if record.supersedes is not None else None,
            "external_id": record.key,
        }
        source = {
            "source_type": _SOURCE[record.trust],
            "session_id": record.scope.session,
            "trust_level": record.trust.value,
        }
        row = {key: value for key, value in row.items() if value is not None}
        row["source"] = {key: value for key, value in source.items() if value is not None}
        row["metadata"] = {
            "agent_memory": {
                key: native[key]
                for key in (
                    "id",
                    "scope",
                    "kind",
                    "data",
                    "provenance",
                    "supersedes",
                    "superseded_by",
                    "last_used_at",
                    "use_count",
                )
            }
        }
        memories.append(row)
    export_meta = {
        "id": str(uuid4()),
        "created_at": utcnow().isoformat(),
        "checksum": _checksum(memories),
    }
    if scope.user is not None:
        export_meta["user_id"] = scope.user
    return _json(
        {
            "mif_version": "2.0",
            "generator": {"name": "agent-memory", "version": __version__},
            "export_meta": export_meta,
            "memories": memories,
            "knowledge_graph": None,
            "vendor_extensions": {},
        }
    )


def _read_mif(document: dict[str, Any]) -> list[dict[str, Any]]:
    if document.get("mif_version") != "2.0":
        raise ValueError("expected MIF version 2.0")
    memories = document.get("memories")
    if not isinstance(memories, list):
        raise ValueError("MIF memories must be an array")
    export_meta = _object(document.get("export_meta", {}))
    if "checksum" in export_meta and export_meta["checksum"] != _checksum(memories):
        raise ValueError("MIF checksum mismatch")
    return [_mif_row(_object(item), export_meta.get("user_id")) for item in memories]


def _mif_row(item: dict[str, Any], user_id: Any) -> dict[str, Any]:
    identifier = _string(item.get("id"), "MIF id")
    if UUID(identifier).version != 4:
        raise ValueError("MIF id must be a UUID v4")
    extension = _object(_object(item.get("metadata", {})).get("agent_memory", {}))
    source = _object(item.get("source", {}))
    memory_type = _string(item.get("memory_type", "semantic"), "memory_type")
    data = _object(extension.get("data", {}))
    try:
        kind = MemoryKind(memory_type)
    except ValueError:
        kind = MemoryKind.SEMANTIC
        if "kind" not in extension:
            data = {**data, _MIF_TYPE: memory_type}
    trust = source.get("trust_level")
    if trust not in tuple(Trust):
        trust = next(
            (trust for trust, origin in _SOURCE.items() if origin == source.get("source_type")),
            Trust.EXTERNAL,
        )
    return {
        **extension,
        "format_version": 1,
        "id": extension.get("id", identifier),
        "text": item.get("content"),
        "scope": extension.get(
            "scope",
            {
                "user": item.get("user_id", user_id),
                "agent": item.get("agent_id"),
                "tenant": item.get("namespace"),
                "session": source.get("session_id"),
            },
        ),
        "kind": extension.get("kind", kind),
        "trust": trust,
        "key": item.get("external_id"),
        "data": data,
        "created_at": item.get("created_at"),
        "valid_from": item.get("valid_from", item.get("created_at")),
        "invalid_at": item.get("valid_until"),
        "supersedes": extension.get("supersedes", item.get("parent_id")),
    }


def _ump_id(value: str) -> str:
    if value.startswith("urn:ump:"):
        return _ump_urn(value)
    try:
        raw = UUID(value).bytes
    except ValueError:
        raw = sha256(value.encode("utf-8")).digest()[:16]
    return "urn:ump:" + b32encode(raw).decode("ascii").lower().rstrip("=")


def _ump_urn(value: Any) -> str:
    identifier = _string(value, "UMP id")
    if not identifier.startswith("urn:ump:") or identifier == "urn:ump:":
        raise ValueError("UMP ids must be urn:ump: identifiers")
    return identifier


def _ump(record: MemoryRecord) -> dict[str, Any]:
    native = _native(record)
    owner = next(
        field
        for field in (
            record.scope.user,
            record.scope.tenant,
            record.scope.agent,
            record.scope.session,
        )
        if field is not None
    )
    scope = {
        "owner": owner,
        "project": record.scope.tenant,
        "agent": record.scope.agent,
        "session": record.scope.session,
        "visibility": "private",
    }
    return {
        "ump": "1.0",
        "id": _ump_id(record.id),
        "kind": record.kind.value,
        "body": {"text": record.text, "structured": record.data},
        "scope": {key: value for key, value in scope.items() if value is not None},
        "time": {
            "created": native["created_at"],
            "observed": native["created_at"],
            "valid_from": native["valid_from"],
            "valid_to": native["invalid_at"],
        },
        "lifecycle": {"status": "active"},
        "supersedes": [_ump_id(record.supersedes)] if record.supersedes else [],
        "superseded_by": [_ump_id(record.superseded_by)] if record.superseded_by else [],
        "provenance": {
            "actor": owner
            if record.trust is Trust.USER_STATED
            else (record.scope.agent or record.provenance.writer or "agent-memory"),
            "actor_kind": {
                Trust.USER_STATED: "user",
                Trust.AGENT_INFERRED: "agent",
                Trust.TOOL_OUTPUT: "scan",
                Trust.EXTERNAL: "import",
            }[record.trust],
            "method": record.provenance.writer or "import",
            "evidence": [{"ref": ref} for ref in record.provenance.sources],
        },
        "extensions": {
            "agent_memory": {
                key: native[key]
                for key in (
                    "id",
                    "scope",
                    "trust",
                    "key",
                    "provenance",
                    "last_used_at",
                    "use_count",
                    "supersedes",
                    "superseded_by",
                )
            }
        },
    }


def _ump_extension(item: dict[str, Any]) -> dict[str, Any]:
    return _object(_object(item.get("extensions", {})).get("agent_memory", {}))


def _ump_link(value: Any, ids: dict[str, str]) -> str | None:
    if not isinstance(value, list) or len(value) > 1:
        raise ValueError("UMP history requires at most one ID per link field")
    if not value:
        return None
    urn = _ump_urn(value[0])
    return ids.get(urn, urn)


def _ump_row(item: dict[str, Any], ids: dict[str, str]) -> dict[str, Any]:
    if item.get("ump") != "1.0":
        raise ValueError("expected UMP 1.0")
    if item.get("integrity") or item.get("consent"):
        raise ValueError("UMP integrity and consent policies are not supported")
    body = _object(item.get("body"))
    time = _object(item.get("time"))
    scope = _object(item.get("scope"))
    owner = _string(scope.get("owner"), "UMP scope.owner")
    if scope.get("visibility", "private") != "private":
        raise ValueError("only private UMP records are supported")
    status = _object(item.get("lifecycle", {})).get("status", "active")
    if status not in ("active", "tombstoned"):
        raise ValueError("unsupported UMP lifecycle status")
    kind = item.get("kind")
    if kind not in tuple(MemoryKind):
        raise ValueError(f"unsupported UMP kind: {kind!r}")
    extension = _ump_extension(item)
    provenance = _object(item.get("provenance", {}))
    refs = [_object(entry).get("ref") for entry in provenance.get("evidence", [])]
    invalid_at = time.get("valid_to")
    valid_from = time.get("valid_from", time.get("created"))
    if status == "tombstoned" and invalid_at is None:
        invalid_at = valid_from
    return {
        **extension,
        "format_version": 1,
        "id": ids[_ump_urn(item.get("id"))],
        "text": body.get("text"),
        "data": body.get("structured", {}),
        "kind": kind,
        "trust": extension.get("trust", "external"),
        "provenance": extension.get("provenance", {"writer": "ump", "sources": refs}),
        "scope": extension.get(
            "scope",
            {
                "tenant": scope.get("project"),
                "user": scope.get("user", owner),
                "agent": scope.get("agent"),
                "session": scope.get("session"),
            },
        ),
        "created_at": time.get("created"),
        "valid_from": valid_from,
        "invalid_at": invalid_at,
        "supersedes": extension.get("supersedes", _ump_link(item.get("supersedes", []), ids)),
        "superseded_by": extension.get(
            "superseded_by", _ump_link(item.get("superseded_by", []), ids)
        ),
    }
