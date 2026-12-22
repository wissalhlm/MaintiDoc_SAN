from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.evaluation.scenario_runner import run_scenarios
from src.evaluation.evaluation_runner import save_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Évalue les ~150 scénarios automobiles.")
    parser.add_argument("--mode", choices=["retrieval", "agent", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Nombre max de scénarios agent.")
    parser.add_argument("--scenarios", type=Path, default=None)
    parser.add_argument("--roles", default="technicien,chef_atelier")
    args = parser.parse_args()

    settings = get_settings()
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    report = run_scenarios(settings=settings, scenarios_path=args.scenarios,
                           mode=args.mode, max_agent=args.limit, default_roles=roles)
    path = save_report(report, settings)
    print(json.dumps({"report": str(path), "metrics": report["metrics"],
                      "per_category": report["per_category"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
