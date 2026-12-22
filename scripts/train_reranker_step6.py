from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.retrieval.reranker_step6 import run_step6_reranker


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune le reranker (triplets, split par document, eval 3 voies, MLflow).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--scenarios", type=Path, default=None)
    parser.add_argument("--roles", default="admin")
    args = parser.parse_args()

    settings = get_settings()
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    report = run_step6_reranker(
        settings=settings, scenarios_path=args.scenarios,
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, roles=roles,
    )
    print(json.dumps({
        "train_stats": report["train_stats"],
        "val_stats": report["val_stats"],
        "adapted_model_path": report["adapted_model_path"],
        "comparison": report["comparison"],
        "mlflow_logged": report.get("mlflow_logged"),
        "report": report.get("report_path"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
