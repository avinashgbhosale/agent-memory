import sys
from importlib import import_module

import pytest

from agent_memory import Memory, Scope


@pytest.mark.parametrize(
    ("module", "symbol", "missing", "extra"),
    [
        ("crewai", "CrewAIStorageBackend", "crewai.memory.types", "crewai"),
        ("openai_agents", "openai_agents_tools", "agents", "openai-agents"),
    ],
)
def test_optional_import(
    monkeypatch: pytest.MonkeyPatch, module: str, symbol: str, missing: str, extra: str
) -> None:
    monkeypatch.setitem(sys.modules, missing, None)
    integration = import_module(f"agent_memory.integrations.{module}")
    with pytest.raises(ImportError) as error:
        getattr(integration, symbol)(Memory(), Scope(user="alice"))
    assert f'pip install "agent-memory[{extra}]"' in str(error.value)
