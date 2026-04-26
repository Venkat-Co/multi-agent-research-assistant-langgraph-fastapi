from __future__ import annotations

from app.core.models import DraftResult
from app.core.text import dedupe_sentences, select_relevant_sentences


class InternetHelper:
    def __init__(self, web_search_client) -> None:
        self.web_search_client = web_search_client

    def run(self, query: str, top_k: int) -> DraftResult:
        hits = self.web_search_client.search(query, top_k=top_k)
        best_score = hits[0].score if hits else 0.0
        if not hits or best_score < 0.08:
            return DraftResult(
                helper="internet",
                answer="I don't know based on the available web sources.",
                confidence=0.0,
                metadata={"top_score": best_score, "hit_count": len(hits)},
            )

        sentences = select_relevant_sentences(query, [hit.content for hit in hits], limit=min(5, top_k + 2))
        answer = " ".join(dedupe_sentences(sentences)) or "I don't know based on the available web sources."
        confidence = min(1.0, sum(hit.score for hit in hits) / max(len(hits), 1))
        return DraftResult(
            helper="internet",
            answer=answer,
            citations=hits,
            confidence=confidence,
            evidence=[hit.content for hit in hits],
            metadata={"top_score": best_score, "hit_count": len(hits)},
        )
