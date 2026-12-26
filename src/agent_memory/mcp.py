"""Serve fixed-scope memory tools over MCP stdio."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any

from .exceptions import ScopeError
from .integrations import _extra_import_error, _require_extra
from .memory import Memory
from .stores.sqlite import SQLiteStore
from .tools import MemoryTools
from .types import Scope, Trust

if TYPE_CHECKING:
    from mcp.server import Server, ServerRequestContext


def create_server(
    memory: Memory,
    scope: Scope,
    *,
    writer: str = "mcp",
    default_trust: Trust | str = Trust.AGENT_INFERRED,
    default_max_tokens: int | None = None,
) -> Server[dict[str, Any]]:
    """Create an MCP server exposing search, save, forget, and history.

    The caller owns the memory and must close it when the server stops.

    Args:
        memory: Memory to expose over MCP.
        scope: Application-selected scope for every tool call.
        writer: Provenance label for saved records.
        default_trust: Trust value for saved records.
        default_max_tokens: Default token budget for the formatted recall context.

    Raises:
        ImportError: If the MCP extra is not installed.
    """
    try:
        from mcp import types
        from mcp.server import Server
    except ImportError as exc:
        raise _extra_import_error("mcp") from exc

    jsonschema = _require_extra("jsonschema", "mcp")
    tools = MemoryTools(
        memory,
        scope,
        writer=writer,
        default_trust=default_trust,
        default_max_tokens=default_max_tokens,
    )
    specs = {spec.name: spec for spec in tools.specs()}
    validators = {
        name: jsonschema.Draft202012Validator(spec.parameters) for name, spec in specs.items()
    }
    lock = Lock()

    def invoke(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with lock:
            return specs[name].handler(**arguments)

    async def list_tools(
        _context: ServerRequestContext[dict[str, Any]],
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=spec.name, description=spec.description, input_schema=spec.parameters
                )
                for spec in specs.values()
            ]
        )

    async def call_tool(
        _context: ServerRequestContext[dict[str, Any]], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        arguments = params.arguments or {}
        validator = validators.get(params.name)
        payload: dict[str, Any]
        if validator is None:
            payload = {"error": "Unknown memory tool"}
        elif (error := next(validator.iter_errors(arguments), None)) is not None:
            payload = {"error": f"Invalid tool arguments: {error.message}"}
        else:
            try:
                payload = await asyncio.to_thread(invoke, params.name, arguments)
            except ValueError as exc:
                payload = {"error": str(exc)}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
            structured_content=payload,
            is_error="error" in payload,
        )

    return Server("agent-memory", on_list_tools=list_tools, on_call_tool=call_tool)


@dataclass(frozen=True)
class _Options:
    scope: Scope
    db: str
    writer: str
    trust: Trust
    max_tokens: int | None


def _parse_args(argv: Sequence[str] | None) -> _Options:
    parser = argparse.ArgumentParser(description="Serve agent memory over MCP stdio.")
    for field in ("user", "tenant", "agent", "session"):
        env = f"AGENT_MEMORY_{field.upper()}"
        parser.add_argument(
            f"--{field}", default=os.environ.get(env), help=f"{field} scope ({env})"
        )
    parser.add_argument(
        "--db",
        default=os.environ.get("AGENT_MEMORY_DB", "memory.db"),
        help="SQLite path (AGENT_MEMORY_DB; default: memory.db)",
    )
    parser.add_argument("--writer", default="mcp", help="writer label (default: mcp)")
    parser.add_argument(
        "--trust",
        choices=[trust.value for trust in Trust],
        default=Trust.AGENT_INFERRED.value,
        help="trust for saved records",
    )
    parser.add_argument("--max-tokens", type=int, help="default recall context token budget")
    args = parser.parse_args(argv)
    try:
        scope = Scope(user=args.user, tenant=args.tenant, agent=args.agent, session=args.session)
    except ScopeError as exc:
        parser.error(f"{exc}; use the scope flags or corresponding AGENT_MEMORY_* variables")
    if args.max_tokens is not None and args.max_tokens < 0:
        parser.error("--max-tokens must be non-negative")
    return _Options(scope, args.db, args.writer, Trust(args.trust), args.max_tokens)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the memory server over stdin and stdout.

    Args:
        argv: CLI arguments, or `None` to use the process arguments.
    """
    options = _parse_args(argv)
    try:
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise _extra_import_error("mcp") from exc

    async def serve(server: Server[dict[str, Any]]) -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    with Memory(SQLiteStore(options.db)) as memory:
        server = create_server(
            memory,
            options.scope,
            writer=options.writer,
            default_trust=options.trust,
            default_max_tokens=options.max_tokens,
        )
        asyncio.run(serve(server))


if __name__ == "__main__":
    main()
