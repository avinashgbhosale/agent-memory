import asyncio
import sys
from pathlib import Path

import pytest

from agent_memory import Memory, Scope, SQLiteStore, Trust
from agent_memory.mcp import _parse_args, create_server

mcp = pytest.importorskip("mcp")
stdio = pytest.importorskip("mcp.client.stdio")
server_module = pytest.importorskip("mcp.server")


@pytest.fixture
def clear_mcp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("USER", "TENANT", "AGENT", "SESSION", "DB"):
        monkeypatch.delenv(f"AGENT_MEMORY_{name}", raising=False)


@pytest.mark.usefixtures("clear_mcp_env")
def test_mcp_cli_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = _parse_args(["--agent", "planner"])
    assert defaults.scope == Scope(agent="planner")
    assert (defaults.db, defaults.writer, defaults.trust, defaults.max_tokens) == (
        "memory.db",
        "mcp",
        Trust.AGENT_INFERRED,
        None,
    )

    for key, value in {
        "USER": "bob",
        "TENANT": "org",
        "AGENT": "researcher",
        "SESSION": "s1",
        "DB": "env.db",
    }.items():
        monkeypatch.setenv(f"AGENT_MEMORY_{key}", value)
    env = _parse_args([])
    assert env.scope == Scope(user="bob", tenant="org", agent="researcher", session="s1")
    assert env.db == "env.db"

    options = _parse_args(
        [
            "--user",
            "alice",
            "--session",
            "s2",
            "--db",
            ":memory:",
            "--writer",
            "client",
            "--trust",
            "external",
            "--max-tokens",
            "0",
        ]
    )
    assert options.scope == Scope(user="alice", tenant="org", agent="researcher", session="s2")
    assert (options.db, options.writer, options.trust, options.max_tokens) == (
        ":memory:",
        "client",
        Trust.EXTERNAL,
        0,
    )


@pytest.mark.usefixtures("clear_mcp_env")
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "a scope needs at least one"),
        (["--user", " "], "scope fields must be non-empty"),
        (["--user", "alice", "--max-tokens", "-1"], "--max-tokens must be non-negative"),
    ],
)
def test_mcp_cli_errors(args: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        _parse_args(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_create_server() -> None:
    server = create_server(Memory(), Scope(user="alice"))
    assert isinstance(server, server_module.Server)
    assert server.create_initialization_options().capabilities.tools is not None


def test_mcp_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    with pytest.raises(ImportError) as error:
        create_server(Memory(), Scope(user="alice"))
    assert 'pip install "agent-memory[mcp]"' in str(error.value)


def test_mcp_stdio(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    with Memory(SQLiteStore(db)) as memory:
        bob_id = memory.remember("Bob prefers pnpm", scope=Scope(user="bob")).record.id

    async def run() -> None:
        process = mcp.StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "agent_memory.mcp",
                "--db",
                str(db),
                "--user",
                "alice",
                "--writer",
                "test-client",
                "--trust",
                "external",
                "--max-tokens",
                "0",
            ],
        )
        async with (
            stdio.stdio_client(process) as (read, write),
            mcp.ClientSession(read, write) as client,
        ):
            assert (await client.initialize()).server_info.name == "agent-memory"
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {
                "memory_search",
                "memory_save",
                "memory_forget",
                "memory_history",
            }
            for tool in tools.values():
                assert "scope" not in tool.input_schema["properties"]
                assert tool.input_schema["additionalProperties"] is False

            empty = await client.call_tool("memory_search", {"query": "pnpm"})
            assert empty.structured_content["records"] == []
            invalid = await client.call_tool(
                "memory_save", {"text": "wrong scope", "scope": {"user": "bob"}}
            )
            assert invalid.is_error
            hidden = await client.call_tool("memory_forget", {"record_id": bob_id})
            hidden_history = await client.call_tool("memory_history", {"record_id": bob_id})
            assert hidden.is_error and hidden_history.is_error
            assert (
                hidden.structured_content
                == hidden_history.structured_content
                == {
                    "error": "Memory record not found",
                }
            )

            saved = await client.call_tool("memory_save", {"text": "Alice prefers pnpm"})
            assert not saved.is_error
            record = saved.structured_content["record"]
            assert record["trust"] == "external"
            search = await client.call_tool("memory_search", {"query": "pnpm"})
            assert search.structured_content == {
                "records": [record],
                "context": "",
                "truncated": True,
            }
            history = await client.call_tool("memory_history", {"record_id": record["id"]})
            assert history.structured_content == {"records": [record]}
            forgotten = await client.call_tool(
                "memory_forget", {"record_id": record["id"], "reason": "obsolete"}
            )
            assert forgotten.structured_content == {"deleted": 1}

    asyncio.run(asyncio.wait_for(run(), timeout=20))
    with Memory(SQLiteStore(db)) as memory:
        assert memory.get(bob_id, scope=Scope(user="bob")).text == "Bob prefers pnpm"
        assert not memory.recall(scope=Scope(user="alice"))
        assert memory.decisions(scope=Scope(user="alice"))[-1].reason == "obsolete"
