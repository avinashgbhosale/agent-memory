"""Ranking by relevance and recency."""

from __future__ import annotations

import math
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


class ReciprocalRankFusion:
    """Combine keyword, vector and recency ranks without comparing their raw scores."""

    def __init__(
        self,
        *,
        k: int = 60,
        keyword_weight: float = 1.0,
        vector_weight: float = 1.0,
        recency_weight: float = 0.5,
    ) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        weights = (keyword_weight, vector_weight, recency_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("weights must be finite and non-negative")
        self.k = k
        self.keyword_weight = keyword_weight
        self.vector_weight = vector_weight
        self.recency_weight = recency_weight

    def rank(self, hits: Sequence[ScoredRecord], now: datetime) -> list[ScoredRecord]:
        """Rank a single list of search hits by relevance and recency."""
        return self.fuse(sorted(hits, key=lambda hit: hit.score, reverse=True), (), now)

    def fuse(
        self,
        keyword_hits: Sequence[ScoredRecord],
        vector_hits: Sequence[ScoredRecord],
        now: datetime,
    ) -> list[ScoredRecord]:
        """Fuse two best-first lists and rank their union by recency as well."""
        candidates = {hit.record.id: hit.record for hit in (*keyword_hits, *vector_hits)}
        recent = sorted(
            candidates.values(),
            key=lambda record: (record.valid_from, record.created_at),
            reverse=True,
        )
        scores = dict.fromkeys(candidates, 0.0)
        for weight, ids in (
            (self.keyword_weight, [hit.record.id for hit in keyword_hits]),
            (self.vector_weight, [hit.record.id for hit in vector_hits]),
            (self.recency_weight, [record.id for record in recent]),
        ):
            for rank, record_id in enumerate(ids, start=1):
                scores[record_id] += weight / (self.k + rank)
        return sorted(
            (ScoredRecord(candidates[record_id], score) for record_id, score in scores.items()),
            key=lambda hit: (hit.score, hit.record.created_at),
            reverse=True,
        )
