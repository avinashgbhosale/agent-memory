"""Embedding helpers and a dependency-free feature hasher."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence

from .protocols import Embedder
from .text import tokenize

EmbedFn = Callable[[Sequence[str]], list[Sequence[float]]]
EmbedderLike = Embedder | EmbedFn


def embed_texts(embedder: EmbedderLike, texts: Sequence[str]) -> list[Sequence[float]]:
    """Embed a batch, checking that each text has a corresponding vector."""
    vectors = embedder.embed(texts) if isinstance(embedder, Embedder) else embedder(texts)
    if len(vectors) != len(texts):
        raise ValueError("embedder must return one vector per text")
    return vectors


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return cosine similarity, or zero for empty, zero-norm or mismatched vectors."""
    if len(a) != len(b):
        return 0.0
    norm_a, norm_b = math.hypot(*a), math.hypot(*b)
    if not norm_a or not norm_b:
        return 0.0
    cosine = sum((x / norm_a) * (y / norm_b) for x, y in zip(a, b, strict=True))
    return max(-1.0, min(cosine, 1.0))


class HashingEmbedder:
    """Hash word unigrams and character n-grams into normalized vectors."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        """Return deterministic vectors without a model or network access."""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        words = tokenize(text)
        for word in words:
            self._add(vector, "w:" + word)
        normalized = " ".join(words)
        for size in range(3, 6):
            for start in range(len(normalized) - size + 1):
                self._add(vector, "c:" + normalized[start : start + size])
        norm = math.hypot(*vector)
        return [value / norm for value in vector] if norm else vector

    def _add(self, vector: list[float], feature: str) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        code = int.from_bytes(digest, "little")
        vector[(code >> 1) % self.dimensions] += 1 if code & 1 else -1
