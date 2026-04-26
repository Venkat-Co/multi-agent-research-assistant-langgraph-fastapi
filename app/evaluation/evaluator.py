from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from app.core.models import AskRequest, ResearchResult
from app.core.text import keyword_tokens, lexical_score
from app.evaluation.dataset import EvaluationExample


class RegressionEvaluator:
    RELEVANCE_SCORE_NORMALIZER = 0.15

    def __init__(self, workflow, faithfulness_threshold: float, relevance_threshold: float, latency_threshold_ms: int) -> None:
        self.workflow = workflow
        self.faithfulness_threshold = faithfulness_threshold
        self.relevance_threshold = relevance_threshold
        self.latency_threshold_ms = latency_threshold_ms

    def _query_alignment(self, query: str, answer: str) -> float:
        query_tokens = set(keyword_tokens(query))
        answer_tokens = set(keyword_tokens(answer))
        if not query_tokens:
            return 1.0
        return len(query_tokens & answer_tokens) / len(query_tokens)

    def _answer_relevance(
        self,
        query: str,
        answer: str,
        required_keywords: list[str],
        reference_answer: str,
        result: ResearchResult,
    ) -> float:
        if "i don't know" in answer.lower():
            return 0.0
        lowered = answer.lower()
        if not required_keywords:
            citation_alignment = min(
                1.0,
                max((citation.score for citation in result.citations), default=0.0) / self.RELEVANCE_SCORE_NORMALIZER,
            )
            return max(self._query_alignment(query, answer), lexical_score(reference_answer, answer), citation_alignment)
        covered = sum(1 for keyword in required_keywords if keyword.lower() in lowered)
        keyword_coverage = covered / len(required_keywords)
        reference_overlap = max(lexical_score(reference_answer, answer), lexical_score(answer, reference_answer))
        query_overlap = self._query_alignment(query, answer)
        citation_alignment = min(
            1.0,
            max((citation.score for citation in result.citations), default=0.0) / self.RELEVANCE_SCORE_NORMALIZER,
        )
        return max(query_overlap, keyword_coverage, reference_overlap, citation_alignment)

    def _faithfulness(self, result: ResearchResult, query: str) -> float:
        if "i don't know" in result.answer.lower():
            return 1.0
        answer_tokens = [token for token in keyword_tokens(result.answer) if len(token) > 2]
        if not answer_tokens:
            return 0.0
        support_text = " ".join([query, *result.evidence_texts]).lower()
        supported = sum(1 for token in answer_tokens if token in support_text)
        return supported / len(answer_tokens)

    def _try_ragas(self, rows: list[dict]) -> dict[str, float] | None:  # pragma: no cover - optional integration
        try:
            from datasets import Dataset
            from ragas import evaluate
        except ImportError:
            return None
        try:
            dataset = Dataset.from_dict(
                {
                    "question": [row["query"] for row in rows],
                    "answer": [row["answer"] for row in rows],
                    "ground_truth": [row["reference_answer"] for row in rows],
                    "contexts": [row["reference_contexts"] for row in rows],
                }
            )
            results = evaluate(dataset)
            return {key: float(value) for key, value in results.items()}
        except Exception:
            return None

    def run(self, dataset: list[EvaluationExample], limit: int | None = None) -> dict:
        rows: list[dict] = []
        selected = dataset[:limit] if limit else dataset
        for example in selected:
            started = time.perf_counter()
            result = self.workflow.ask(AskRequest(query=example.query, use_cache=False))
            wall_latency_ms = (time.perf_counter() - started) * 1000
            relevance = self._answer_relevance(
                example.query,
                result.answer,
                example.required_keywords,
                example.reference_answer,
                result,
            )
            faithfulness = self._faithfulness(result, example.query)
            rows.append(
                {
                    "id": example.id,
                    "query": example.query,
                    "expected_route": example.expected_route,
                    "actual_route": result.route,
                    "answer": result.answer,
                    "reference_answer": example.reference_answer,
                    "reference_contexts": example.reference_contexts,
                    "required_keywords": example.required_keywords,
                    "faithfulness": round(faithfulness, 4),
                    "answer_relevance": round(relevance, 4),
                    "latency_ms": round(wall_latency_ms, 2),
                    "route_match": result.route == example.expected_route,
                }
            )

        faithfulness_scores = [row["faithfulness"] for row in rows]
        relevance_scores = [row["answer_relevance"] for row in rows]
        latencies = [row["latency_ms"] for row in rows]
        route_matches = [row["route_match"] for row in rows]

        summary = {
            "dataset_size": len(rows),
            "faithfulness": round(mean(faithfulness_scores), 4),
            "answer_relevance": round(mean(relevance_scores), 4),
            "average_latency_ms": round(mean(latencies), 2),
            "route_accuracy": round(sum(route_matches) / len(route_matches), 4),
            "thresholds": {
                "faithfulness": self.faithfulness_threshold,
                "answer_relevance": self.relevance_threshold,
                "average_latency_ms": self.latency_threshold_ms,
            },
        }

        ragas_scores = self._try_ragas(rows)
        if ragas_scores:
            summary["ragas"] = ragas_scores

        summary["pass"] = (
            summary["faithfulness"] >= self.faithfulness_threshold
            and summary["answer_relevance"] >= self.relevance_threshold
            and summary["average_latency_ms"] <= self.latency_threshold_ms
        )
        return {"summary": summary, "rows": rows}

    def write_report(self, path: Path, report: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": report["summary"],
            "rows": report["rows"],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
