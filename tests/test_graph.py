from __future__ import annotations

import unittest

from app.agents.router import RouterHelper
from app.main import workflow


class GraphTests(unittest.TestCase):
    def test_router_prefers_knowledge_when_score_is_high(self) -> None:
        router = RouterHelper(knowledge_threshold=0.18, hybrid_threshold=0.10)
        decision = router.route("What is the default top-k retrieval value?", 0.31)
        self.assertEqual(decision.route, "knowledge")

    def test_router_prefers_hybrid_for_fresh_queries_with_knowledge_signal(self) -> None:
        router = RouterHelper(knowledge_threshold=0.18, hybrid_threshold=0.10)
        decision = router.route("What is the latest guidance for faithfulness scoring?", 0.12)
        self.assertEqual(decision.route, "hybrid")

    def test_workflow_backend_is_declared(self) -> None:
        self.assertIn(workflow.workflow_backend, {"builtin", "langgraph"})


if __name__ == "__main__":
    unittest.main()
