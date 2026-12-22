"""Seed reproductible de la base MCP fictive (10 véhicules, ~40 interventions).

Usage :
    python scripts/seed_mcp_db.py            # crée si absente/vide
    python scripts/seed_mcp_db.py --reset    # supprime et recrée
    python scripts/seed_mcp_db.py --verify   # affiche les compteurs
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mcp.demo_db import DemoDB, default_db_path, reset_db  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Recrée la base depuis zéro.")
    parser.add_argument("--verify", action="store_true", help="Affiche les compteurs.")
    args = parser.parse_args()

    path = default_db_path()
    if args.reset:
        path = reset_db(path)
        print(f"Base recréée : {path}")
    else:
        DemoDB(path)  # auto-seed si vide
        print(f"Base prête (seed auto si vide) : {path}")

    conn = sqlite3.connect(str(path))
    for table in ("vehicles", "interventions", "repair_orders"):
        n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {n}")
    conn.close()
    if args.verify:
        db = DemoDB(path)
        print("Véhicules :", [v["vehicle_id"] for v in db.list_vehicles()])
        print("Ordres ouverts :", db.get_open_orders().__len__())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
