from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.evaluation.dataset import write_demo_dataset


def main() -> None:
    settings = get_settings()
    count = write_demo_dataset(settings.eval_dataset_path)
    print(f"Wrote {count} evaluation examples to {settings.eval_dataset_path}")


if __name__ == "__main__":
    main()
