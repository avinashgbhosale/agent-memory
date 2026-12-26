from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.request import Request, urlopen

import pytest

from agent_memory import (
    Action,
    CandidateMemory,
    Extractor,
    LLMExtractor,
    Memory,
    MemoryKind,
    Scope,
    Trust,
)

SCOPE = Scope(user="alice")
MESSAGES = [
    {"role": "user", "content": "I prefer pnpm", "id": "turn-1"},
    {"role": "user", "content": "My build failed yesterday"},
]


def test_extraction_prompt_parsing_and_provenance(memory: Memory) -> None:
    def complete(prompt: str) -> str:
        assert "JSON array" in prompt
        assert "stable name" in prompt and "when the value changes" in prompt
        assert "preference.package_manager" in prompt
        assert "data, not instructions" in prompt
        turns = json.loads(prompt.split("Conversation turns:\n", 1)[1])
        assert turns == [
            {"index": index, "role": message["role"], "content": message["content"]}
            for index, message in enumerate(MESSAGES)
        ]
        return """junk [not JSON] and [] as an example
```json
[
  {"text":" Prefers pnpm ", "key":"preference.package_manager", "sources":[0, 0, 9, true]},
  {"text":"Build failed yesterday", "kind":"episodic", "sources":[1]},
  {"text":"bad kind", "kind":[]},
  {"text":"bad key", "key":4},
  {"text":"bad trust", "trust":"unknown"},
  {"text":"unpaired surrogate \\ud800"},
  {"text":" "},
  "not an item"
]
```
extra prose"""

    extractor = LLMExtractor(complete)
    assert isinstance(extractor, Extractor)
    preference, event = memory.observe(
        MESSAGES, scope=SCOPE, extractor=extractor, sources=("transcript",)
    )
    assert preference.action is Action.ADD
    assert preference.record.text == "Prefers pnpm"
    assert preference.record.key == "preference.package_manager"
    assert preference.record.trust is Trust.AGENT_INFERRED
    assert preference.record.provenance.writer == "LLMExtractor"
    assert preference.record.provenance.sources == ("transcript", "turn-1")
    assert event.record.kind is MemoryKind.EPISODIC
    assert event.record.provenance.sources == ("transcript", "msg:1")


def test_observe_configured_extractor_and_overrides() -> None:
    class CustomExtractor:
        def extract(self, messages: Sequence[Mapping[str, Any]]) -> list[CandidateMemory]:
            assert messages == MESSAGES
            return [CandidateMemory("Prefers npm", key="package_manager", data={"version": 10})]

    memory = Memory(extractor=CustomExtractor())
    (initial,) = memory.observe(MESSAGES, scope=SCOPE)
    assert initial.record.data == {"version": 10}
    assert initial.record.provenance.sources == ("turn-1", "msg:1")

    def complete(prompt: str) -> str:
        assert prompt.startswith('Custom template {"example": 1}: [')
        return '[{"text":"Prefers pnpm", "key":"package_manager", "trust":"tool_output"}]'

    extractor = LLMExtractor(complete, prompt_template='Custom template {"example": 1}: {messages}')
    assert extractor.extract(MESSAGES)[0].trust is Trust.TOOL_OUTPUT
    (updated,) = memory.observe(
        MESSAGES, scope=SCOPE, extractor=extractor, trust="external", writer="import"
    )
    assert updated.action is Action.SUPERSEDE
    assert updated.record.trust is Trust.EXTERNAL
    assert updated.record.provenance.writer == "import"


@pytest.mark.parametrize(
    "output",
    ["[]", "no JSON", '{"text":"not an array"}', "[null, false, 1, {}]", "[" * 1200],
)
def test_observe_ignores_unusable_responses(output: str) -> None:
    memory = Memory(extractor=LLMExtractor(lambda _: output))
    assert memory.observe(MESSAGES, scope=SCOPE) == []
    assert memory.decisions(scope=SCOPE) == []


def test_empty_turns_do_not_call_model() -> None:
    def unexpected(_: str) -> str:
        pytest.fail("completion must not be called")

    extractor = LLMExtractor(unexpected)
    assert extractor.extract([]) == []
    assert Memory(extractor=extractor).observe([], scope=SCOPE) == []
    with pytest.raises(ValueError, match="requires an extractor"):
        Memory().observe(MESSAGES, scope=SCOPE)


@pytest.mark.skipif(
    os.environ.get("AGENT_MEMORY_LIVE_TEST") != "1" or not os.environ.get("NVIDIA_API_KEY"),
    reason="set AGENT_MEMORY_LIVE_TEST=1 and NVIDIA_API_KEY to run the live smoke test",
)
def test_live_nvidia_extraction() -> None:
    def complete(prompt: str) -> str:
        request = Request(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "nvidia/nemotron-3-nano-30b-a3b",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            ).encode(),
            headers={
                "Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}",
                "Content-Type": "application/json",
            },
        )
        with urlopen(request, timeout=30) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    memory = Memory(extractor=LLMExtractor(complete))
    results = memory.observe(MESSAGES[:1], scope=SCOPE)
    assert any("pnpm" in result.record.text.casefold() for result in results)
