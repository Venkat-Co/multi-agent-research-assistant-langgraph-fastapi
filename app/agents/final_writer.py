from __future__ import annotations

from app.core.models import DraftResult, SearchHit
from app.core.text import dedupe_sentences, lexical_score, split_sentences


class FinalWriter:
    def run(self, query: str, route: str, drafts: list[DraftResult]) -> tuple[str, list[SearchHit], float]:
        useful_drafts = [draft for draft in drafts if "i don't know" not in draft.answer.lower()]
        if not useful_drafts:
            return "I don't know based on the available sources.", [], 0.0

        ordered = useful_drafts
        if route in {"internet", "hybrid"}:
            ordered = sorted(useful_drafts, key=lambda draft: 0 if draft.helper == "internet" else 1)

        sentence_candidates: list[tuple[float, int, str]] = []
        citations: list[SearchHit] = []
        seen_uris: set[str] = set()
        for draft_index, draft in enumerate(ordered):
            for sentence in split_sentences(draft.answer):
                sentence_candidates.append((lexical_score(query, sentence), draft_index, sentence))
            for citation in draft.citations:
                if citation.uri in seen_uris:
                    continue
                seen_uris.add(citation.uri)
                citations.append(citation)

        sentence_candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        merged_sentences = dedupe_sentences([sentence for score, _, sentence in sentence_candidates if score > 0])[:3]
        if not merged_sentences:
            merged_sentences = dedupe_sentences([sentence for _, _, sentence in sentence_candidates])[:2]
        answer = " ".join(merged_sentences).strip()
        if not answer:
            answer = "I don't know based on the available sources."

        confidence = sum(draft.confidence for draft in useful_drafts) / max(len(useful_drafts), 1)
        return answer, citations, min(1.0, confidence)
