"""The default ranker: keyword relevance blended with recency."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from .types import ScoredRecord


class RecencyRanker:
    """Blend each hit's keyword score with how recently the record was written.

    Keyword scores are divided by the best score in the batch, so they fall in
    0..1. Recency is `0.5 ** (age / half_life)`. The final score is
    `(1 - recency_weight) * keyword + recency_weight * recency`.
    """

    def __init__(self, *, half_life_days: float = 30.0, recency_weight: float = 0.3) -> None:
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        if not 0.0 <= recency_weight <= 1.0:
            raise ValueError("recency_weight must be between 0 and 1")
        self.half_life_days = half_life_days
        self.recency_weight = recency_weight

    def recency(self, written: datetime, now: datetime) -> float:
        """Return the recency score of a record written at `written`."""
        age_days = max((now - written).total_seconds(), 0.0) / 86400.0
        return float(0.5 ** (age_days / self.half_life_days))

    def rank(self, hits: Sequence[ScoredRecord], now: datetime) -> list[ScoredRecord]:
        best = max((hit.score for hit in hits), default=0.0)
        ranked = []
        for hit in hits:
            keyword = hit.score / best if best > 0 else 0.0
            recency = self.recency(hit.record.valid_from, now)
            score = (1.0 - self.recency_weight) * keyword + self.recency_weight * recency
            ranked.append(ScoredRecord(hit.record, score))
        ranked.sort(key=lambda hit: (hit.score, hit.record.created_at), reverse=True)
        return ranked
