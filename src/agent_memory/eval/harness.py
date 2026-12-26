"""Replay writes and measure recall on labeled probes."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from ..context import estimate_tokens
from ..memory import Clock, Memory
from ..types import Action, MemoryKind, MemoryRecord, Scope, Trust, utcnow

Event = Mapping[str, Any]
MemoryFactory = Callable[[Clock], Memory]
_DEFAULT_SCOPE = Scope(user="eval")


@dataclass(frozen=True)
class ProbeResult:
    """Retrieval measurements for one query."""

    query: str
    limit: int
    recall_at_k: float | None
    reciprocal_rank: float | None
    stale: bool
    tokens_injected: int
    latency_ms: float


@dataclass(frozen=True)
class EvalReport:
    """Aggregate retrieval metrics and their underlying probe results."""

    recall_at_k: float
    mrr: float
    stale_fact_rate: float
    avg_tokens_injected: float
    latency_p50_ms: float
    latency_p95_ms: float
    write_count: int
    probe_count: int
    k: int
    probes: tuple[ProbeResult, ...]
    labeled_probe_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready report."""
        result = asdict(self)
        result["probes"] = list(result["probes"])
        return result


def load_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read newline-delimited replay events, ignoring blank lines."""
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if not isinstance(event, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield event


def _default_memory(clock: Clock) -> Memory:
    return Memory(clock=clock)


def run_eval(
    events: Iterable[Event],
    *,
    memory_factory: MemoryFactory = _default_memory,
    k: int = 5,
    max_tokens: int | None = None,
) -> EvalReport:
    """Replay events in order with a fresh Memory supplied by the factory."""
    return _run_eval(events, memory_factory, k, max_tokens)


def _run_eval(
    events: Iterable[Event],
    memory_factory: MemoryFactory,
    k: int,
    max_tokens: int | None,
    on_probe: Callable[[Event, str], None] | None = None,
) -> EvalReport:
    _integer(k, "k", minimum=1)
    _budget(max_tokens)
    moment = utcnow()
    write_count = 0
    retired: dict[str, tuple[MemoryRecord, datetime]] = {}
    probes = []
    with memory_factory(lambda: moment) as memory:
        for number, event in enumerate(events, start=1):
            try:
                timestamp = event.get("timestamp")
                moment = (
                    moment + timedelta(microseconds=1)
                    if timestamp is None
                    else (_timestamp(timestamp))
                )
                scope = _scope(event)
                if event.get("type") == "write":
                    key = event.get("key")
                    if key is not None and not isinstance(key, str):
                        raise ValueError("key must be a string or null")
                    result = memory.remember(
                        _text(event.get("text"), "text"),
                        scope=scope,
                        key=key,
                        kind=MemoryKind(event.get("kind", "semantic")),
                        trust=Trust(event.get("trust", "user_stated")),
                    )
                    write_count += 1
                    if result.action is Action.SUPERSEDE and result.previous is not None:
                        retired[result.previous.id] = (result.previous, moment)
                elif event.get("type") == "probe":
                    probe, context = _probe(memory, event, scope, moment, retired, k, max_tokens)
                    probes.append(probe)
                    if on_probe is not None:
                        on_probe(event, context)
                else:
                    raise ValueError("type must be write or probe")
            except (TypeError, ValueError) as error:
                raise ValueError(f"event {number}: {error}") from error

    recalls = [probe.recall_at_k for probe in probes if probe.recall_at_k is not None]
    ranks = [probe.reciprocal_rank for probe in probes if probe.reciprocal_rank is not None]
    latencies = sorted(probe.latency_ms for probe in probes)
    return EvalReport(
        recall_at_k=mean(recalls) if recalls else 0.0,
        mrr=mean(ranks) if ranks else 0.0,
        stale_fact_rate=mean(probe.stale for probe in probes) if probes else 0.0,
        avg_tokens_injected=mean(probe.tokens_injected for probe in probes) if probes else 0.0,
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
        write_count=write_count,
        probe_count=len(probes),
        k=k,
        probes=tuple(probes),
        labeled_probe_count=len(recalls),
    )


def _probe(
    memory: Memory,
    event: Event,
    scope: Scope,
    moment: datetime,
    retired: dict[str, tuple[MemoryRecord, datetime]],
    k: int,
    max_tokens: int | None,
) -> tuple[ProbeResult, str]:
    query = _text(event.get("query"), "query")
    limit = _integer(event.get("limit", k), "limit", minimum=1)
    budget = _budget(event.get("max_tokens", max_tokens))
    keys = _labels(event, "expected_keys")
    substrings = _labels(event, "expected_substrings", fold=True)
    stale = _labels(event, "stale_substrings", fold=True)

    start = perf_counter()
    result = memory.recall(query, scope=scope, limit=limit, max_tokens=budget, as_of=moment)
    latency = (perf_counter() - start) * 1000

    matched_keys: set[str] = set()
    matched_text: set[str] = set()
    reciprocal = 0.0
    has_stale = False
    for rank, record in enumerate(result.records, start=1):
        key_hits = {record.key} if record.key is not None and record.key in keys else set()
        text = record.text.casefold()
        text_hits = {value for value in substrings if value in text}
        if not reciprocal and (key_hits or text_hits):
            reciprocal = 1 / rank
        matched_keys.update(key_hits)
        matched_text.update(text_hits)
        old = retired.get(record.id)
        has_stale |= any(value in text for value in stale) or (
            old is not None and scope.can_see(old[0].scope) and old[1] <= moment
        )
    total = len(keys) + len(substrings)
    probe = ProbeResult(
        query=query,
        limit=limit,
        recall_at_k=(len(matched_keys) + len(matched_text)) / total if total else None,
        reciprocal_rank=reciprocal if total else None,
        stale=has_stale,
        tokens_injected=estimate_tokens(result.context),
        latency_ms=latency,
    )
    return probe, result.context


def _timestamp(value: Any) -> datetime:
    text = _text(value, "timestamp")
    moment = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    if moment.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return moment


def _scope(event: Event) -> Scope:
    if "scope" not in event:
        return _DEFAULT_SCOPE
    scope = event["scope"]
    if not isinstance(scope, dict):
        raise ValueError("scope must be an object")
    return Scope(**scope)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    return value


def _integer(value: Any, field: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _budget(value: Any) -> int | None:
    return None if value is None else _integer(value, "max_tokens", minimum=0)


def _labels(event: Event, field: str, *, fold: bool = False) -> set[str]:
    labels = event.get(field, [])
    if not isinstance(labels, list) or not all(
        isinstance(label, str) and label.strip() for label in labels
    ):
        raise ValueError(f"{field} must be an array of non-empty strings")
    return {label.casefold() if fold else label for label in labels}


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    index = (len(values) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def format_table(report: EvalReport) -> str:
    """Format aggregate metrics as a plain-text table."""
    rows = [
        ("Writes", str(report.write_count)),
        ("Probes (labeled)", f"{report.probe_count} ({report.labeled_probe_count})"),
        ("Recall@k", f"{report.recall_at_k:.4f}"),
        ("MRR", f"{report.mrr:.4f}"),
        ("Stale-fact rate", f"{report.stale_fact_rate:.4f}"),
        ("Avg tokens injected", f"{report.avg_tokens_injected:.2f}"),
        ("Latency p50 (ms)", f"{report.latency_p50_ms:.3f}"),
        ("Latency p95 (ms)", f"{report.latency_p95_ms:.3f}"),
    ]
    return "\n".join(f"{name:<22} {value:>12}" for name, value in [("Metric", "Value"), *rows])
