"""Command-line entry point for memory evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from functools import partial
from pathlib import Path

from .eval import format_table, load_jsonl, openai_complete, run_eval, run_longmemeval
from .eval.longmemeval import _load_instances
from .memory import Clock, Memory
from .protocols import Ranker
from .rank import RecencyRanker
from .stores import SQLiteStore
from .types import ScoredRecord


class _StoreOrder:
    def rank(self, hits: Sequence[ScoredRecord], now: datetime) -> list[ScoredRecord]:
        return list(hits)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and print evaluation results."""
    parser = argparse.ArgumentParser(prog="agent-memory")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("eval", help="replay writes and score recall probes")
    command.add_argument("dataset", type=Path)
    command.add_argument("--store", choices=("memory", "sqlite"), default="memory")
    command.add_argument("--sqlite-path", type=Path)
    command.add_argument("--ranker", choices=("recency", "none"), default="recency")
    command.add_argument("--half-life-days", default=30.0, type=float)
    command.add_argument("--recency-weight", default=0.3, type=float)
    command.add_argument("--k", default=5, type=int)
    command.add_argument("--max-tokens", type=int)
    command.add_argument("--format", choices=("table", "json"), default="table")
    command.add_argument("--longmemeval", action="store_true")
    command.add_argument(
        "--limit", type=int, help="evaluate only the first N LongMemEval questions"
    )
    command.add_argument("--include-assistant", action="store_true", help="include both chat roles")
    command.add_argument(
        "--api-base", help="chat completions API base, e.g. http://localhost:8000/v1"
    )
    command.add_argument("--model")
    command.add_argument("--api-key-env", help="environment variable containing the API key")
    args = parser.parse_args(argv)

    if args.store != "sqlite" and args.sqlite_path is not None:
        command.error("--sqlite-path requires --store sqlite")
    model_options = (args.api_base, args.model, args.api_key_env)
    if not args.longmemeval and (
        any(option is not None for option in (*model_options, args.limit)) or args.include_assistant
    ):
        command.error("model, --limit and --include-assistant options require --longmemeval")
    if any(option is not None for option in model_options) and not (args.api_base and args.model):
        command.error("QA requires both --api-base and --model")
    if args.limit is not None and args.limit < 0:
        command.error("--limit must be non-negative")

    try:
        ranker: Ranker = (
            _StoreOrder()
            if args.ranker == "none"
            else RecencyRanker(
                half_life_days=args.half_life_days, recency_weight=args.recency_weight
            )
        )

        def factory(clock: Clock) -> Memory:
            store = SQLiteStore(args.sqlite_path or ":memory:") if args.store == "sqlite" else None
            return Memory(store, ranker=ranker, clock=clock)

        if args.longmemeval:
            api_key = os.environ.get(args.api_key_env) if args.api_key_env is not None else None
            if args.api_key_env is not None and not api_key:
                command.error(f"environment variable {args.api_key_env!r} is unset or empty")
            complete = (
                partial(openai_complete, api_base=args.api_base, model=args.model, api_key=api_key)
                if args.api_base
                else None
            )
            benchmark = run_longmemeval(
                _load_instances(args.dataset)[: args.limit],
                memory_factory=factory,
                k=args.k,
                max_tokens=args.max_tokens,
                complete=complete,
                include_assistant=args.include_assistant,
            )
            if args.format == "json":
                print(json.dumps(benchmark.to_dict(), indent=2))
            else:
                print(format_table(benchmark.retrieval))
                if benchmark.qa_accuracy is not None:
                    print(f"QA accuracy            {benchmark.qa_accuracy:>12.4f}")
        else:
            report = run_eval(
                load_jsonl(args.dataset),
                memory_factory=factory,
                k=args.k,
                max_tokens=args.max_tokens,
            )
            print(
                json.dumps(report.to_dict(), indent=2)
                if args.format == "json"
                else format_table(report)
            )
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        command.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
