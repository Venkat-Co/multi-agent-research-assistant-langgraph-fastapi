from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.evaluation.dataset import load_dataset, write_demo_dataset
from app.evaluation.evaluator import RegressionEvaluator
from app.main import build_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run regression evaluation for the research assistant.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of evaluation examples.")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for the evaluation report JSON.",
    )
    parser.add_argument(
        "--enforce-thresholds",
        action="store_true",
        help="Exit with code 1 when the regression gate fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    if not settings.eval_dataset_path.exists():
        write_demo_dataset(settings.eval_dataset_path)
    dataset = load_dataset(settings.eval_dataset_path)
    workflow = build_workflow()
    evaluator = RegressionEvaluator(
        workflow=workflow,
        faithfulness_threshold=settings.faithfulness_threshold,
        relevance_threshold=settings.relevance_threshold,
        latency_threshold_ms=settings.latency_threshold_ms,
    )
    report = evaluator.run(dataset, limit=args.limit)
    output_path = settings.base_dir / "reports" / "latest_eval.json"
    if args.output:
        output_path = settings.base_dir / args.output
    evaluator.write_report(output_path, report)

    summary = report["summary"]
    print(
        " | ".join(
            [
                f"dataset={summary['dataset_size']}",
                f"faithfulness={summary['faithfulness']}",
                f"answer_relevance={summary['answer_relevance']}",
                f"average_latency_ms={summary['average_latency_ms']}",
                f"route_accuracy={summary['route_accuracy']}",
                f"pass={summary['pass']}",
            ]
        )
    )

    if args.enforce_thresholds and not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
