"""A LangGraph store and LangChain tools backed by scoped memory."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime
from operator import ge, gt, le, lt
from typing import TYPE_CHECKING, Any

from ..memory import Memory
from ..text import tokenize
from ..tools import MemoryTools
from ..types import MemoryRecord, Scope, Trust
from . import _extra_import_error
from ._records import _ScopedRecords

if TYPE_CHECKING:
    from langchain_core.tools import StructuredTool

try:
    from langgraph.store.base import (
        BaseStore,
        GetOp,
        Item,
        ListNamespacesOp,
        MatchCondition,
        Op,
        PutOp,
        Result,
        SearchItem,
        SearchOp,
        get_text_at_path,
    )
except ImportError as exc:
    raise _extra_import_error("langgraph") from exc

_comparisons = {"$gt": gt, "$gte": ge, "$lt": lt, "$lte": le}


class LangGraphMemoryStore(BaseStore):  # type: ignore[misc, unused-ignore]
    """Persist LangGraph items in one exact memory scope.

    Searches use keyword overlap, not an embedding model. TTL is not supported.

    Args:
        memory: Memory used to persist items.
        scope: Application-selected scope. Namespaces are local to this scope.
    """

    def __init__(self, memory: Memory, scope: Scope) -> None:
        self._records = _ScopedRecords(memory, scope, "langgraph")

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Return results in operation order, evaluating reads before writes."""
        with self._records.lock:
            results: list[Result] = []
            writes: dict[tuple[tuple[str, ...], str], PutOp] = {}
            for op in ops:
                if isinstance(op, GetOp):
                    record = self._records.get(_identity(op.namespace, op.key))
                    results.append(_item(record) if record is not None else None)
                elif isinstance(op, PutOp):
                    if op.ttl is not None:
                        raise NotImplementedError("LangGraphMemoryStore does not support TTL")
                    writes[op.namespace, op.key] = op
                    results.append(None)
                elif isinstance(op, SearchOp):
                    results.append(self._search(op))
                elif isinstance(op, ListNamespacesOp):
                    results.append(self._list_namespaces(op))
                else:
                    raise ValueError(f"Unknown LangGraph operation: {type(op).__name__}")
            for write in writes.values():
                self._put(write)
            return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Run a batch on a worker thread."""
        return await asyncio.to_thread(self.batch, ops)

    def _put(self, op: PutOp) -> None:
        identity = _identity(op.namespace, op.key)
        existing = self._records.get(identity)
        if op.value is None:
            if existing is not None:
                self._records.delete(existing)
            return
        value = dict(op.value)
        data = {"namespace": list(op.namespace), "key": op.key, "value": value, "index": op.index}
        if existing is not None:
            if existing.data["value"] == value and existing.data["index"] == op.index:
                return
            data["created_at"] = existing.data.get("created_at", existing.created_at.isoformat())
        self._records.put(identity, json.dumps(value, ensure_ascii=False, sort_keys=True), data)

    def _search(self, op: SearchOp) -> list[SearchItem]:
        terms = set(tokenize(op.query or ""))
        items: list[SearchItem] = []
        for record in self._records.records():
            data = record.data
            namespace = tuple(data["namespace"])
            if namespace[: len(op.namespace_prefix)] != op.namespace_prefix:
                continue
            value = data["value"]
            if op.filter and not _matches(value, op.filter):
                continue
            score: float | None = None
            if terms:
                index = data["index"]
                if index is False:
                    continue
                text = (
                    json.dumps(value, ensure_ascii=False)
                    if index is None
                    else " ".join(part for path in index for part in get_text_at_path(value, path))
                )
                overlap = len(terms.intersection(tokenize(text)))
                if not overlap:
                    continue
                score = overlap / len(terms)
            item = _item(record)
            items.append(
                SearchItem(
                    item.namespace, item.key, item.value, item.created_at, item.updated_at, score
                )
            )
        if terms:
            items.sort(key=lambda item: item.score or 0.0, reverse=True)
        return items[op.offset : op.offset + op.limit]

    def _list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        namespaces = {tuple(record.data["namespace"]) for record in self._records.records()}
        matches = {
            ns[: op.max_depth]
            for ns in namespaces
            if all(_namespace_matches(ns, condition) for condition in op.match_conditions or ())
        }
        return sorted(matches)[op.offset : op.offset + op.limit]


def langgraph_tools(
    memory: Memory,
    scope: Scope,
    *,
    writer: str = "agent",
    default_trust: Trust | str = Trust.AGENT_INFERRED,
    default_max_tokens: int | None = None,
) -> list[StructuredTool]:
    """Wrap fixed-scope memory tools for LangChain or a LangGraph tool node.

    Args:
        memory: Memory to expose to the tools.
        scope: Application-selected scope for all tool calls.
        writer: Provenance label for saved memories.
        default_trust: Trust value for saved memories.
        default_max_tokens: Default recall context budget.
    """
    try:
        from langchain_core.tools import StructuredTool
    except ImportError as exc:
        raise _extra_import_error("langgraph") from exc

    tools = MemoryTools(
        memory,
        scope,
        writer=writer,
        default_trust=default_trust,
        default_max_tokens=default_max_tokens,
    )
    return [
        StructuredTool.from_function(
            spec.handler,
            name=spec.name,
            description=spec.description,
            args_schema=spec.parameters,
        )
        for spec in tools.specs()
    ]


def _identity(namespace: tuple[str, ...], key: str) -> str:
    return json.dumps([namespace, key], ensure_ascii=False)


def _item(record: MemoryRecord) -> Item:
    data = record.data
    created_at = data.get("created_at")
    return Item(
        namespace=tuple(data["namespace"]),
        key=data["key"],
        value=deepcopy(data["value"]),
        created_at=datetime.fromisoformat(created_at) if created_at else record.created_at,
        updated_at=record.created_at,
    )


def _namespace_matches(namespace: tuple[str, ...], condition: MatchCondition) -> bool:
    path = condition.path
    if len(namespace) < len(path):
        return False
    values = (
        namespace[: len(path)]
        if condition.match_type == "prefix"
        else namespace[len(namespace) - len(path) :]
    )
    return all(expected in ("*", actual) for actual, expected in zip(values, path, strict=True))


def _matches(value: Any, pattern: Any) -> bool:
    if isinstance(pattern, dict):
        if any(name.startswith("$") for name in pattern):
            return all(_compare(value, name, target) for name, target in pattern.items())
        return isinstance(value, dict) and all(
            _matches(value.get(name), target) for name, target in pattern.items()
        )
    if isinstance(pattern, (list, tuple)):
        return (
            isinstance(value, (list, tuple))
            and len(value) == len(pattern)
            and all(
                _matches(actual, expected) for actual, expected in zip(value, pattern, strict=True)
            )
        )
    return bool(value == pattern)


def _compare(value: Any, operation: str, target: Any) -> bool:
    if operation == "$eq":
        return bool(value == target)
    if operation == "$ne":
        return bool(value != target)
    compare = _comparisons.get(operation)
    if compare is None:
        raise ValueError(f"Unsupported filter operator: {operation}")
    try:
        return bool(compare(float(value), float(target)))
    except (TypeError, ValueError):
        return False
