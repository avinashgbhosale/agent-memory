"""Framework-neutral tools for one application-selected memory scope."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .exceptions import RecordNotFoundError
from .memory import Memory
from .types import MemoryKind, MemoryRecord, Scope, Trust


@dataclass(frozen=True)
class ToolSpec:
    """A tool's JSON Schema and its bound handler.

    Args:
        name: Name used to call the tool.
        description: What the tool does.
        parameters: JSON Schema for the tool's arguments.
        handler: Function to call with the arguments as keyword arguments.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    @property
    def schema(self) -> dict[str, Any]:
        """Return the descriptive fields without the Python callable."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class MemoryTools:
    """Bind tool calls to a memory and a scope chosen by the application.

    Args:
        memory: Memory the tools read and write.
        scope: Scope derived from the authenticated caller, not model input.
        writer: Provenance label attached to writes.
        default_trust: Trust level attached to writes.
        default_max_tokens: Recall context budget when no budget is supplied.
    """

    def __init__(
        self,
        memory: Memory,
        scope: Scope,
        *,
        writer: str = "agent",
        default_trust: Trust | str = Trust.AGENT_INFERRED,
        default_max_tokens: int | None = None,
    ) -> None:
        self._memory = memory
        self._scope = scope
        self._writer = writer
        self._default_trust = Trust(default_trust)
        self._default_max_tokens = default_max_tokens

    def memory_search(
        self,
        query: str = "",
        limit: int = 5,
        kinds: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Find memories; an empty query lists recent memories.

        The budget limits the formatted context, not the structured records.
        """
        result = self._memory.recall(
            query,
            scope=self._scope,
            limit=limit,
            kinds=kinds,
            max_tokens=self._default_max_tokens if max_tokens is None else max_tokens,
        )
        return {
            "records": [_record_json(record) for record in result.records],
            "context": result.context,
            "truncated": result.truncated,
        }

    def memory_save(
        self, text: str, kind: str = "semantic", key: str | None = None
    ) -> dict[str, Any]:
        """Save a memory, optionally using a stable key to update it later."""
        result = self._memory.remember(
            text,
            scope=self._scope,
            kind=kind,
            key=key,
            trust=self._default_trust,
            writer=self._writer,
        )
        return {"action": result.action.value, "record": _record_json(result.record)}

    def memory_forget(self, record_id: str, reason: str = "") -> dict[str, Any]:
        """Delete a visible memory and all its versions."""
        try:
            return {"deleted": self._memory.forget(record_id, scope=self._scope, reason=reason)}
        except RecordNotFoundError:
            return {"error": "Memory record not found"}

    def memory_history(self, record_id: str) -> dict[str, Any]:
        """Return all versions of a visible memory, oldest first."""
        try:
            records = self._memory.history(record_id, scope=self._scope)
        except RecordNotFoundError:
            return {"error": "Memory record not found"}
        return {"records": [_record_json(record) for record in records]}

    def specs(self) -> list[ToolSpec]:
        """Return the schemas and handlers for the supported tools."""
        kinds = [kind.value for kind in MemoryKind]
        return [
            ToolSpec(
                "memory_search",
                "Find relevant memories, or list recent memories if the query is empty.",
                _parameters(
                    {
                        "query": {"type": "string", "default": ""},
                        "limit": {"type": "integer", "minimum": 1, "default": 5},
                        "kinds": {
                            "type": ["array", "null"],
                            "items": {"type": "string", "enum": kinds},
                        },
                        "max_tokens": {
                            "type": ["integer", "null"],
                            "description": "Token budget for the formatted context only.",
                        },
                    },
                ),
                self.memory_search,
            ),
            ToolSpec(
                "memory_save",
                "Save a fact, event or procedure. Reuse a key to update a saved memory.",
                _parameters(
                    {
                        "text": {"type": "string", "minLength": 1},
                        "kind": {"type": "string", "enum": kinds, "default": "semantic"},
                        "key": {"type": ["string", "null"]},
                    },
                    "text",
                ),
                self.memory_save,
            ),
            ToolSpec(
                "memory_forget",
                "Permanently delete a memory and all its versions by record ID.",
                _parameters(
                    {
                        "record_id": {"type": "string"},
                        "reason": {"type": "string", "default": ""},
                    },
                    "record_id",
                ),
                self.memory_forget,
            ),
            ToolSpec(
                "memory_history",
                "Get all versions of a memory by record ID, oldest first.",
                _parameters({"record_id": {"type": "string"}}, "record_id"),
                self.memory_history,
            ),
        ]

    def schemas(self) -> list[dict[str, Any]]:
        """Return just the JSON-serializable tool descriptions and argument schemas."""
        return [spec.schema for spec in self.specs()]

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Call a named tool with keyword arguments.

        Raises:
            KeyError: If the tool name is unknown.
            TypeError: If required arguments are missing or unexpected names are supplied.
        """
        handlers = {spec.name: spec.handler for spec in self.specs()}
        return handlers[name](**arguments)


def _parameters(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def _record_json(record: MemoryRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "text": record.text,
        "kind": record.kind.value,
        "trust": record.trust.value,
        "key": record.key,
        "valid_from": record.valid_from.isoformat(),
        "invalid_at": record.invalid_at.isoformat() if record.invalid_at else None,
        "is_current": record.is_current,
    }
