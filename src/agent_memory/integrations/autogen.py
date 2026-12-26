"""Fixed-scope memory for AutoGen."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from ..async_memory import AsyncMemory
from ..memory import Memory
from ..types import MemoryRecord, Scope, Trust
from . import _extra_import_error

if TYPE_CHECKING:
    from autogen_core import CancellationToken
    from autogen_core.model_context import ChatCompletionContext

try:
    from autogen_core.memory import Memory as FrameworkMemory
    from autogen_core.memory import (
        MemoryContent,
        MemoryMimeType,
        MemoryQueryResult,
        UpdateContextResult,
    )
    from autogen_core.models import SystemMessage, UserMessage
except ImportError as exc:
    raise _extra_import_error("autogen") from exc


class AutoGenMemory(FrameworkMemory):  # type: ignore[misc, unused-ignore]
    """Expose scoped long-term memory through AutoGen's async memory interface.

    Stores text or JSON objects. Binary and image content are not supported.

    Args:
        memory: Existing async memory or a memory to wrap.
        scope: Application-selected scope. Use a dedicated scope if AutoGen can clear it.
        limit: Default maximum number of recalled records.
        max_tokens: Token budget for the context block added to the model.
    """

    def __init__(
        self,
        memory: AsyncMemory | Memory,
        scope: Scope,
        *,
        limit: int = 5,
        max_tokens: int | None = None,
    ) -> None:
        self._memory = memory if isinstance(memory, AsyncMemory) else AsyncMemory(memory)
        self._scope = scope
        self._limit = limit
        self._max_tokens = max_tokens

    async def query(
        self,
        query: str | MemoryContent,
        cancellation_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> MemoryQueryResult:
        """Recall matching records. Pass `limit` to override the default."""
        _check_cancellation(cancellation_token)
        text = query if isinstance(query, str) else _payload(query)[0]
        result = await self._memory.recall(
            text, scope=self._scope, limit=kwargs.get("limit", self._limit)
        )
        return MemoryQueryResult(results=[_content(record) for record in result.records])

    async def add(
        self, content: MemoryContent, cancellation_token: CancellationToken | None = None
    ) -> None:
        """Save text or JSON content with its MIME type and metadata."""
        _check_cancellation(cancellation_token)
        text, mime = _payload(content)
        await self._memory.remember(
            text,
            scope=self._scope,
            trust=Trust.TOOL_OUTPUT,
            writer="autogen",
            data={
                "content": deepcopy(content.content),
                "mime_type": mime.value,
                "metadata": deepcopy(content.metadata),
            },
        )

    async def update_context(self, model_context: ChatCompletionContext) -> UpdateContextResult:
        """Recall against the latest user message and add a labelled context block."""
        messages = await model_context.get_messages()
        query = ""
        for message in reversed(messages):
            if isinstance(message, UserMessage):
                query = (
                    message.content
                    if isinstance(message.content, str)
                    else " ".join(part for part in message.content if isinstance(part, str))
                )
                break
        result = await self._memory.recall(
            query, scope=self._scope, limit=self._limit, max_tokens=self._max_tokens
        )
        if result.context:
            await model_context.add_message(SystemMessage(content=result.context))
        return UpdateContextResult(
            memories=MemoryQueryResult(results=[_content(record) for record in result.records])
        )

    async def clear(self) -> None:
        """Delete memories inside the configured scope."""
        await self._memory.forget_all(scope=self._scope)

    async def close(self) -> None:
        """Close the underlying memory store."""
        await self._memory.close()


def _check_cancellation(token: CancellationToken | None) -> None:
    if token is not None and token.is_cancelled():
        raise asyncio.CancelledError


def _payload(content: MemoryContent) -> tuple[str, MemoryMimeType]:
    try:
        mime = MemoryMimeType(content.mime_type)
    except ValueError as exc:
        raise ValueError(f"Unsupported AutoGen memory MIME type: {content.mime_type}") from exc
    if mime not in (MemoryMimeType.TEXT, MemoryMimeType.MARKDOWN, MemoryMimeType.JSON):
        raise ValueError(f"Unsupported AutoGen memory MIME type: {content.mime_type}")
    if isinstance(content.content, str):
        return content.content, mime
    if isinstance(content.content, dict) and mime is MemoryMimeType.JSON:
        return json.dumps(content.content, ensure_ascii=False, sort_keys=True), mime
    raise ValueError("AutoGen memory requires text or a JSON object")


def _content(record: MemoryRecord) -> MemoryContent:
    data = (
        record.data if record.provenance.writer == "autogen" and "mime_type" in record.data else {}
    )
    metadata = deepcopy(data.get("metadata") or {})
    metadata["record_id"] = record.id
    return MemoryContent(
        content=deepcopy(data.get("content", record.text)),
        mime_type=MemoryMimeType(data.get("mime_type", MemoryMimeType.TEXT)),
        metadata=metadata,
    )
