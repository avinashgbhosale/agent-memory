# Custom reconcilers and rankers

## Reconciler

The reconciler decides what a new memory means for those already stored. It receives the candidate and the current records in the same scope and kind that share its key or its exact text, and returns a `Verdict`.

```python
from collections.abc import Sequence

from agent_memory import Action, Memory, MemoryRecord, Verdict


class AppendOnlyReconciler:
    """Never supersede: keep every distinct statement."""

    def reconcile(self, candidate: MemoryRecord, existing: Sequence[MemoryRecord]) -> Verdict:
        for record in existing:
            if record.fingerprint == candidate.fingerprint:
                return Verdict(Action.NOOP, record.id, "duplicate")
        return Verdict(Action.ADD, None, "append-only policy")


memory = Memory(reconciler=AppendOnlyReconciler())
```

- Return `Action.ADD`, `Action.SUPERSEDE` or `Action.NOOP`.
- For `SUPERSEDE` and `NOOP`, `target_id` must be the id of one of the `existing` records. If it is not, the candidate is added.
- `reason` is written to the decision log.
- Set `similar_limit` to a positive integer to also receive keyword matches from the same scope and kind. Set `recent_fallback = True` as well to receive recent records if there are no matches for an unkeyed candidate.

The default is `KeyedReconciler`; see [Updates, history and undo](../concepts/updates-and-history.md).

## Ranker

The ranker re-scores and orders the keyword hits from the store.

```python
from collections.abc import Sequence
from datetime import datetime

from agent_memory import Memory, ScoredRecord


class MostUsedRanker:
    """Prefer memories that have been recalled often."""

    def rank(self, hits: Sequence[ScoredRecord], now: datetime) -> list[ScoredRecord]:
        rescored = [
            ScoredRecord(hit.record, hit.score * (1 + hit.record.use_count)) for hit in hits
        ]
        return sorted(rescored, key=lambda hit: hit.score, reverse=True)


memory = Memory(ranker=MostUsedRanker())
```

The ranker receives up to five times `limit` hits (at least 50) and `recall` keeps the first `limit` it returns. It is not called for an empty query, which returns the most recent records.
