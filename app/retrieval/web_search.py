from __future__ import annotations

import json
from pathlib import Path

import httpx

from app.core.models import SearchHit
from app.core.text import lexical_score, short_snippet


class StaticWebSearchClient:
    def __init__(self, corpus_path: Path) -> None:
        self.corpus_path = corpus_path
        payload = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.records: list[dict] = payload["results"]

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        scored: list[tuple[float, dict]] = []
        for record in self.records:
            text = " ".join(
                [
                    record.get("title", ""),
                    record.get("snippet", ""),
                    record.get("content", ""),
                ]
            )
            scored.append((lexical_score(query, text), record))
        scored.sort(key=lambda item: item[0], reverse=True)
        hits: list[SearchHit] = []
        for score, record in scored[:top_k]:
            content = record.get("content", "")
            hits.append(
                SearchHit(
                    id=record["id"],
                    title=record["title"],
                    content=content,
                    uri=record["url"],
                    source_type="web",
                    score=round(score, 4),
                    snippet=record.get("snippet") or short_snippet(content),
                    published_at=record.get("published_at"),
                    metadata={"published_at": record.get("published_at")},
                )
            )
        return hits

    def stats(self) -> dict:
        return {
            "backend": "static",
            "record_count": len(self.records),
            "corpus_path": self.corpus_path.as_posix(),
        }


class TavilyWebSearchClient:
    def __init__(self, api_key: str, fallback_client: StaticWebSearchClient | None = None) -> None:
        self.api_key = api_key
        self.fallback_client = fallback_client
        self.last_error: str | None = None
        self.client = httpx.Client(timeout=8.0)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:  # pragma: no cover - network-dependent
        try:
            response = self.client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": top_k,
                    "include_answer": False,
                    "search_depth": "advanced",
                },
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            self.last_error = str(exc)
            if self.fallback_client is not None:
                return self.fallback_client.search(query, top_k=top_k)
            raise

        self.last_error = None
        hits: list[SearchHit] = []
        for index, record in enumerate(payload.get("results", [])):
            content = record.get("content", "")
            hits.append(
                SearchHit(
                    id=f"tavily-{index}",
                    title=record.get("title", "Web Result"),
                    content=content,
                    uri=record.get("url", ""),
                    source_type="web",
                    score=float(record.get("score", 0.0)),
                    snippet=record.get("content") or short_snippet(content),
                    published_at=record.get("published_date"),
                    metadata={"published_at": record.get("published_date")},
                )
            )
        return hits

    def stats(self) -> dict:
        return {
            "backend": "tavily",
            "configured": bool(self.api_key),
            "fallback_backend": "static" if self.fallback_client is not None else None,
            "last_error": self.last_error,
        }
