from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.evaluation.evaluation_runner import run_answer_evaluation, run_retrieval_evaluation, save_report


def _print_report(report: dict) -> None:
    print(f"Mode: {report.get('mode')} | Questions: {report.get('num_questions')}")
    for key, value in sorted((report.get("metrics") or {}).items()):
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")
    if report.get("error_counts"):
        print("Erreurs:", report["error_counts"])
    if report.get("mlflow_error"):
        print(f"MLflow indisponible: {report['mlflow_error']}")
    elif report.get("mlflow_logged") is False:
        print("MLflow non exécuté (désactivé ou indisponible).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Exécuter l'évaluation MaintiDoc (retrieval et/ou réponses).")
    parser.add_argument("--dataset", type=Path, default=None, help="Chemin du dataset JSON")
    parser.add_argument("--mode", choices=["retrieval", "answer", "both"], default="retrieval")
    parser.add_argument("--top-pages", type=int, default=10)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--roles", default="admin", help="Rôles séparés par des virgules")
    args = parser.parse_args()

    settings = get_settings()
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]

    if args.mode in {"retrieval", "both"}:
        report = run_retrieval_evaluation(settings=settings, dataset_path=args.dataset,
                                        roles=roles, top_pages=args.top_pages)
        path = save_report(report, settings)
        _print_report(report)
        print(f"Rapport: {path}")

    if args.mode in {"answer", "both"}:
        report = run_answer_evaluation(settings=settings, dataset_path=args.dataset,
                                       roles=roles, top_pages=args.top_pages,
                                       max_questions=args.max_questions)
        path = save_report(report, settings)
        _print_report(report)
        print(f"Rapport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
