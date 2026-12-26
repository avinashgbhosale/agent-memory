# MCP server

Install with `pip install "agent-memory[mcp]"`. Tested with the official MCP
Python SDK 2.3.0.

Run the stdio server with either entry point:

```bash
agent-memory-mcp --user alice --db /absolute/path/to/memory.db
# Or use the Python interpreter where the extra is installed:
python -m agent_memory.mcp --user alice --db /absolute/path/to/memory.db
```

Configure at least one scope field. A flag overrides its corresponding
environment variable. The scope is fixed for the lifetime of the process:
clients invoke tools without supplying a scope.

| Flag | Environment variable | Default or purpose |
| --- | --- | --- |
| `--user` | `AGENT_MEMORY_USER` | User scope |
| `--tenant` | `AGENT_MEMORY_TENANT` | Tenant scope |
| `--agent` | `AGENT_MEMORY_AGENT` | Agent scope |
| `--session` | `AGENT_MEMORY_SESSION` | Session scope |
| `--db` | `AGENT_MEMORY_DB` | `memory.db` in the working directory; use `:memory:` for a transient database |
| `--writer` | — | Provenance label; defaults to `mcp` |
| `--trust` | — | Trust for writes; defaults to `agent_inferred` |
| `--max-tokens` | — | Default budget for formatted recall context; unlimited by default |

The server exposes [search, save, forget, and history](memory-tools.md).
`memory_forget` deletes all versions of a visible record. Choose the scope
from trusted application configuration and run a separate process for each
scope you expose. The server does not authenticate clients.

## Claude Desktop

Add the server to `claude_desktop_config.json`. Use the absolute path to
the Python interpreter where the extra was installed, and replace the
database path with a writable location on your machine:

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": [
        "-m", "agent_memory.mcp", "--user", "alice",
        "--db", "/absolute/path/to/memory.db"
      ]
    }
  }
}
```

## Cursor

Add the server to your project's `.cursor/mcp.json`. This example uses
environment variables and the console script installed in your environment:

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "/absolute/path/to/.venv/bin/agent-memory-mcp",
      "env": {
        "AGENT_MEMORY_USER": "alice",
        "AGENT_MEMORY_DB": "/absolute/path/to/memory.db"
      }
    }
  }
}
```
