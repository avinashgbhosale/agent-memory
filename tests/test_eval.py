from __future__ import annotations

import json
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from agent_memory import InMemoryStore, Memory, Scope, ScoredRecord
from agent_memory.cli import main
from agent_memory.eval import (
    JUDGE_PROMPT,
    convert_longmemeval,
    convert_longmemeval_file,
    harness,
    load_jsonl,
    longmemeval,
    openai_complete,
    run_eval,
    run_longmemeval,
)
from agent_memory.memory import Clock

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "eval_sample.jsonl"


class StaleStore(InMemoryStore):
    def search(self, scope: Scope, text: str, **kwargs: Any) -> list[ScoredRecord]:
        return [ScoredRecord(record, 1.0) for record in self.query(scope, include_invalid=True)]


class OlderFirst:
    def rank(self, hits: list[ScoredRecord], now: datetime) -> list[ScoredRecord]:
        return list(reversed(hits))


def test_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([0.0, 0.125, 1.0, 1.25, 2.0, 2.5, 3.0, 3.25])
    monkeypatch.setattr(harness, "perf_counter", lambda: next(times))

    def factory(clock: Clock) -> Memory:
        return Memory(StaleStore(), clock=clock, ranker=OlderFirst())

    report = run_eval(
        [
            {"type": "write", "text": "red", "key": "color"},
            {"type": "write", "text": "blue", "key": "color"},
            {"type": "probe", "query": "color", "expected_substrings": ["BLUE", "green"]},
            {"type": "probe", "query": "color", "expected_keys": ["color"], "max_tokens": 0},
            {
                "type": "probe",
                "query": "color",
                "expected_keys": ["color"],
                "scope": {"user": "other"},
            },
            {"type": "probe", "query": "color", "limit": 1, "max_tokens": 0},
        ],
        memory_factory=factory,
        k=2,
    )
    assert report.write_count == 2
    assert report.probe_count == 4
    assert report.labeled_probe_count == 3
    assert report.recall_at_k == 0.5
    assert report.mrr == 0.5
    assert report.stale_fact_rate == 0.75
    assert report.probes[0].tokens_injected == 62
    assert report.avg_tokens_injected == 15.5
    assert report.latency_p50_ms == 250
    assert report.latency_p95_ms == pytest.approx(462.5)
    assert report.probes[-1].recall_at_k is None


def test_empty_and_invalid_events(tmp_path: Path) -> None:
    report = run_eval([])
    assert report.probes == ()
    assert report.recall_at_k == report.mrr == report.latency_p95_ms == 0
    with pytest.raises(ValueError, match="event 1: timestamp must be timezone-aware"):
        run_eval([{"type": "probe", "query": "color", "timestamp": "2026-01-01"}])
    with pytest.raises(ValueError, match="event 1: expected_keys"):
        run_eval([{"type": "probe", "query": "color", "expected_keys": "color"}])
    path = tmp_path / "broken.jsonl"
    path.write_text("\n[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.jsonl:2: expected a JSON object"):
        list(load_jsonl(path))


@pytest.mark.parametrize("store", ["memory", "sqlite"])
@pytest.mark.parametrize("output", ["table", "json"])
def test_sample_cli(
    store: str, output: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["eval", str(SAMPLE), "--format", output, "--store", store, "--ranker", "none"]
    if store == "sqlite":
        args += ["--sqlite-path", str(tmp_path / "sample.db")]
    assert main(args) == 0
    text = capsys.readouterr().out
    if output == "json":
        report = json.loads(text)
        assert report["write_count"] == 7
        assert report["probe_count"] == 5
        assert report["recall_at_k"] == 1.0
        assert report["stale_fact_rate"] == 0.0
    else:
        assert "Recall@k" in text
        assert "Latency p95" in text


@pytest.fixture
def example() -> dict[str, Any]:
    return {
        "question_id": "first",
        "question_type": "single-session-user",
        "question": "What color do I like?",
        "answer": "blue",
        "question_date": "2024/05/30 (Thu) 13:45",
        "haystack_dates": ["2024/05/30 (Thu) 13:00", "2024/05/29 (Wed) 11:00"],
        "haystack_session_ids": ["fact", "other"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "My favorite color is blue."},
                {"role": "assistant", "content": "I'll remember that."},
            ],
            [{"role": "user", "content": "Where is the bakery?"}],
        ],
        "answer_session_ids": ["fact"],
    }


def test_longmemeval_conversion_and_retrieval(example: dict[str, Any], tmp_path: Path) -> None:
    instances = [example, {**example, "question_id": "second"}]
    events = convert_longmemeval(instances, include_assistant=True)
    assert [event["key"] for event in events if event["type"] == "write"] == [
        "other",
        "fact",
        "other",
        "fact",
    ]
    assert events[1]["timestamp"] == "2024-05-30T13:00:00+00:00"
    assert events[1]["text"].endswith("assistant: I'll remember that.")
    assert events[-1]["scope"] == {"user": "second"}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(instances), encoding="utf-8")
    output = tmp_path / "output.jsonl"
    assert convert_longmemeval_file(path, output) == 6
    assert list(load_jsonl(output)) == convert_longmemeval(instances)
    result = run_longmemeval(instances, k=1)
    assert result.retrieval.recall_at_k == result.retrieval.mrr == 1.0
    assert result.qa_accuracy is None
    assert result.qa_count == 0
    assert run_longmemeval([]).retrieval.probe_count == 0


def test_longmemeval_qa(example: dict[str, Any]) -> None:
    prompts: list[str] = []
    replies = iter(["It is blue.", "YES", "Not enough information.", "NO"])

    def complete(prompt: str) -> str:
        prompts.append(prompt)
        return next(replies)

    result = run_longmemeval([example, {**example, "question_id": "second"}], complete=complete)
    assert result.qa_accuracy == 0.5
    assert result.qa_count == 2
    assert "My favorite color is blue." in prompts[0]
    assert prompts[1].startswith(JUDGE_PROMPT.split("{example}")[0])
    assert '"reference": "blue"' in prompts[1]
    assert '"response": "It is blue."' in prompts[1]
    with pytest.raises(ValueError, match="judge must return YES or NO"):
        run_longmemeval([example], complete=lambda _: "not a verdict")


def test_openai_compatible_request(monkeypatch: pytest.MonkeyPatch) -> None:
    class Opener:
        def open(self, request: Any, *, timeout: float) -> BytesIO:
            assert request.full_url == "https://example.test/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer sample"
            assert timeout == 60.0
            assert json.loads(request.data)["messages"] == [{"role": "user", "content": "Hi"}]
            return BytesIO(b'{"choices":[{"message":{"content":"Hello"}}]}')

    monkeypatch.setattr(longmemeval, "build_opener", lambda _: Opener())
    assert (
        openai_complete("Hi", api_base="https://example.test/v1/", model="test", api_key="sample")
        == "Hello"
    )
    with pytest.raises(ValueError, match="HTTP"):
        openai_complete("Hi", api_base="file:///tmp", model="test")
