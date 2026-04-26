from __future__ import annotations

import hashlib
import math

from app.core.text import keyword_tokens


EMBEDDING_DIMENSION = 128


def _stable_hash(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def hashed_embedding(text: str, dimension: int = EMBEDDING_DIMENSION) -> list[float]:
    vector = [0.0] * dimension
    for token in keyword_tokens(text):
        index = _stable_hash(f"index:{token}") % dimension
        sign = -1.0 if _stable_hash(f"sign:{token}") % 2 else 1.0
        vector[index] += sign

    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right))
