"""Adapter-owned records stored within one exact scope."""

from __future__ import annotations

from copy import deepcopy
from threading import RLock
from typing import Any

from ..memory import Memory
from ..types import MemoryRecord, Scope, Trust


class _ScopedRecords:
    def __init__(self, memory: Memory, scope: Scope, writer: str) -> None:
        self._memory = memory
        self._scope = scope
        self._writer = writer
        self.lock = RLock()

    def _key(self, identity: str) -> str:
        return f"agent_memory.{self._writer}:{identity}"

    def get(self, identity: str) -> MemoryRecord | None:
        for record in self._memory.store.query(
            self._scope, exact_scope=True, key=self._key(identity)
        ):
            if self._owns(record):
                return record
        return None

    def records(self) -> list[MemoryRecord]:
        return [
            record
            for record in self._memory.store.query(self._scope, exact_scope=True)
            if self._owns(record)
        ]

    def _owns(self, record: MemoryRecord) -> bool:
        return (
            record.provenance.writer == self._writer
            and record.key is not None
            and record.key.startswith(self._key(""))
        )

    def put(self, identity: str, text: str, data: dict[str, Any]) -> None:
        key = self._key(identity)
        text = f"{text}\n[{key.encode().hex()}]"
        existing = self.get(identity)
        if existing is None:
            self._memory.remember(
                text,
                scope=self._scope,
                key=key,
                data=deepcopy(data),
                trust=Trust.TOOL_OUTPUT,
                writer=self._writer,
            )
        elif existing.data != data:
            self._memory.replace(
                existing.id, text, scope=self._scope, data=deepcopy(data), writer=self._writer
            )

    def delete(self, record: MemoryRecord) -> None:
        self._memory.forget(record.id, scope=self._scope)
