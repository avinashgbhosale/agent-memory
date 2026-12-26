"""Serialization shared by the server stores."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from ..types import Action, Decision, MemoryKind, MemoryRecord, Provenance, Scope, Trust

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


def to_ts(moment: datetime) -> int:
    return (moment - _EPOCH) // _MICROSECOND


def from_ts(value: int) -> datetime:
    return _EPOCH + timedelta(microseconds=value)


def scope_parts(scope: Scope) -> tuple[str | None, ...]:
    return scope.tenant, scope.user, scope.agent, scope.session


def record_fields(record: MemoryRecord) -> dict[str, Any]:
    return dict(
        id=record.id,
        text=record.text,
        kind=record.kind.value,
        trust=record.trust.value,
        key=record.key,
        fingerprint=record.fingerprint,
        data=json.dumps(record.data),
        tenant=record.scope.tenant,
        user_id=record.scope.user,
        agent=record.scope.agent,
        session=record.scope.session,
        writer=record.provenance.writer,
        sources=json.dumps(record.provenance.sources),
        created_at=to_ts(record.created_at),
        valid_from=to_ts(record.valid_from),
        invalid_at=None if record.invalid_at is None else to_ts(record.invalid_at),
        supersedes=record.supersedes,
        superseded_by=record.superseded_by,
        last_used_at=None if record.last_used_at is None else to_ts(record.last_used_at),
        use_count=record.use_count,
    )


def to_record(fields: dict[str, Any]) -> MemoryRecord:
    return MemoryRecord(
        id=fields["id"],
        text=fields["text"],
        scope=Scope(fields["tenant"], fields["user_id"], fields["agent"], fields["session"]),
        kind=MemoryKind(fields["kind"]),
        trust=Trust(fields["trust"]),
        key=fields["key"],
        data=json.loads(fields["data"]),
        provenance=Provenance(fields["writer"], tuple(json.loads(fields["sources"]))),
        created_at=from_ts(fields["created_at"]),
        valid_from=from_ts(fields["valid_from"]),
        invalid_at=None if fields["invalid_at"] is None else from_ts(fields["invalid_at"]),
        supersedes=fields["supersedes"],
        superseded_by=fields["superseded_by"],
        last_used_at=(None if fields["last_used_at"] is None else from_ts(fields["last_used_at"])),
        use_count=fields["use_count"],
    )


def decision_fields(decision: Decision) -> dict[str, Any]:
    return dict(
        id=decision.id,
        at=to_ts(decision.at),
        action=decision.action.value,
        tenant=decision.scope.tenant,
        user_id=decision.scope.user,
        agent=decision.scope.agent,
        session=decision.scope.session,
        record_id=decision.record_id,
        related_id=decision.related_id,
        reason=decision.reason,
    )


def to_decision(fields: dict[str, Any]) -> Decision:
    return Decision(
        id=fields["id"],
        at=from_ts(fields["at"]),
        action=Action(fields["action"]),
        scope=Scope(fields["tenant"], fields["user_id"], fields["agent"], fields["session"]),
        record_id=fields["record_id"],
        related_id=fields["related_id"],
        reason=fields["reason"],
    )
