from __future__ import annotations

import unittest

from app.core.config import get_settings
from app.evaluation.dataset import build_demo_dataset
from app.evaluation.evaluator import RegressionEvaluator
from app.main import build_workflow


class EvaluationTests(unittest.TestCase):
    def test_demo_dataset_size(self) -> None:
        dataset = build_demo_dataset()
        self.assertEqual(len(dataset), 200)

    def test_regression_summary_shape(self) -> None:
        settings = get_settings()
        evaluator = RegressionEvaluator(
            workflow=build_workflow(),
            faithfulness_threshold=settings.faithfulness_threshold,
            relevance_threshold=settings.relevance_threshold,
            latency_threshold_ms=settings.latency_threshold_ms,
        )
        report = evaluator.run(build_demo_dataset(), limit=12)
        self.assertIn("summary", report)
        self.assertIn("faithfulness", report["summary"])
        self.assertIn("answer_relevance", report["summary"])


if __name__ == "__main__":
    unittest.main()
