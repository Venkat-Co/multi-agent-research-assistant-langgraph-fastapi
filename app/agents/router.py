from __future__ import annotations

from app.core.models import RouteDecision
from app.core.text import keyword_tokens


class RouterHelper:
    FRESHNESS_CUES = {
        "fresh",
        "new",
        "now",
        "up-to-date",
    }
    INTERNAL_CUES = {
        "agent",
        "api",
        "assistant",
        "cache",
        "ci",
        "deployment",
        "docs",
        "document",
        "faithfulness",
        "helper",
        "knowledge",
        "langfuse",
        "ragas",
        "retrieval",
        "router",
        "stored",
        "system",
        "trace",
    }
    META_ROUTING_CUES = {
        "cue",
        "hint",
        "recognize",
        "signal",
        "word",
    }

    def __init__(self, knowledge_threshold: float, hybrid_threshold: float) -> None:
        self.knowledge_threshold = knowledge_threshold
        self.hybrid_threshold = hybrid_threshold

    def route(self, query: str, knowledge_score: float) -> RouteDecision:
        tokens = set(keyword_tokens(query))
        requires_freshness = bool(tokens & self.FRESHNESS_CUES)
        internal_intent = bool(tokens & self.INTERNAL_CUES)
        routing_meta_question = bool(tokens & self.META_ROUTING_CUES)
        if requires_freshness and internal_intent and routing_meta_question and knowledge_score >= self.hybrid_threshold:
            return RouteDecision(
                route="knowledge",
                reason="The question is about routing policy itself, so stored knowledge should answer it.",
                knowledge_score=knowledge_score,
                requires_freshness=False,
            )
        if requires_freshness and knowledge_score >= self.hybrid_threshold:
            if internal_intent:
                return RouteDecision(
                    route="hybrid",
                    reason="Freshness cues detected and stored knowledge looks relevant.",
                    knowledge_score=knowledge_score,
                    requires_freshness=True,
                )
            return RouteDecision(
                route="internet",
                reason="Freshness cues dominate and the query looks web-led.",
                knowledge_score=knowledge_score,
                requires_freshness=True,
            )
        if requires_freshness:
            return RouteDecision(
                route="internet",
                reason="Freshness cues detected, so the internet helper should lead.",
                knowledge_score=knowledge_score,
                requires_freshness=True,
            )
        if knowledge_score >= self.knowledge_threshold or (internal_intent and knowledge_score >= self.hybrid_threshold):
            return RouteDecision(
                route="knowledge",
                reason="Stored knowledge cleared the routing confidence threshold.",
                knowledge_score=knowledge_score,
                requires_freshness=False,
            )
        return RouteDecision(
            route="internet",
            reason="Stored knowledge was weak, so the internet helper should gather more evidence.",
            knowledge_score=knowledge_score,
            requires_freshness=False,
        )
