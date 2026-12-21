from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.retrieval.reranker_adapter import adapt_reranker


def main() -> int:
    parser = argparse.ArgumentParser(description="Adapter/fine-tuner le reranker MaintiDoc sur le corpus indexé.")
    parser.add_argument("--mode", choices=["calibration", "cross_encoder", "full"], default="calibration")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--top-pages", type=int, default=5)
    parser.add_argument("--roles", default="admin")
    args = parser.parse_args()

    settings = get_settings()
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    report = adapt_reranker(
        settings=settings,
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        roles=roles,
        top_pages=args.top_pages,
    )
    print(json.dumps({
        "mode": report["mode"],
        "baseline": report["baseline_metrics"],
        "after": report["metrics"],
        "deltas": report["deltas"],
        "weights": report["calibrated_weights"],
        "adapted_model_path": report["adapted_model_path"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
