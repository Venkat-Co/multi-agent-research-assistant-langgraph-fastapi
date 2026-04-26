from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "which",
    "with",
}

TOKEN_SYNONYMS = {
    "answering": "answer",
    "answers": "answer",
    "cached": "cache",
    "caching": "cache",
    "chunked": "chunk",
    "chunks": "chunk",
    "current": "fresh",
    "documents": "document",
    "freshness": "fresh",
    "helpers": "helper",
    "latest": "fresh",
    "queries": "query",
    "recent": "fresh",
    "routing": "route",
    "split": "chunk",
    "stored": "store",
    "today": "fresh",
    "traces": "trace",
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def canonicalize_token(token: str) -> str:
    if token in TOKEN_SYNONYMS:
        return TOKEN_SYNONYMS[token]
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
        token = token[:-1]
    return TOKEN_SYNONYMS.get(token, token)


def tokenize(text: str) -> list[str]:
    return [canonicalize_token(token) for token in re.findall(r"[a-z0-9][a-z0-9\-']*", normalize_text(text))]


def keyword_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def estimate_tokens(text: str) -> int:
    if not text.strip():
        return 0
    return max(1, math.ceil(len(text.split()) * 1.3))


def lexical_score(query: str, text: str) -> float:
    query_tokens = keyword_tokens(query)
    text_tokens = keyword_tokens(text)
    if not query_tokens or not text_tokens:
        return 0.0

    query_counter = Counter(query_tokens)
    text_counter = Counter(text_tokens)
    overlap = sum(min(count, text_counter[token]) for token, count in query_counter.items())
    norm = math.sqrt(sum(query_counter.values()) * sum(text_counter.values()))
    phrase_bonus = 0.15 if normalize_text(query) in normalize_text(text) else 0.0
    return min(1.0, (overlap / norm) + phrase_bonus)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def select_relevant_sentences(query: str, texts: list[str], limit: int = 4) -> list[str]:
    scored: list[tuple[float, str]] = []
    for text in texts:
        for sentence in split_sentences(text):
            scored.append((lexical_score(query, sentence), sentence))
    scored.sort(key=lambda item: item[0], reverse=True)

    results: list[str] = []
    seen: set[str] = set()
    for score, sentence in scored:
        normalized = normalize_text(sentence)
        if score <= 0 or normalized in seen:
            continue
        seen.add(normalized)
        results.append(sentence)
        if len(results) >= limit:
            break
    return results


def dedupe_sentences(sentences: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        normalized = normalize_text(sentence)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(sentence.strip())
    return unique


def short_snippet(text: str, max_chars: int = 180) -> str:
    clean = re.sub(r"\s+", " ", text.strip())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."
