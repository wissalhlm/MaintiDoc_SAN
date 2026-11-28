from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.common.exceptions import MaintiDocError
from src.security.authentication import save_user


def main() -> int:
    parser = argparse.ArgumentParser(description="Créer ou mettre à jour un utilisateur MaintiDoc (hash bcrypt).")
    parser.add_argument("username")
    parser.add_argument("role", choices=["admin", "technician"])
    parser.add_argument("password", help="Mot de passe en clair (min. 8 caractères) — n'est jamais stocké")
    args = parser.parse_args()
    try:
        save_user(args.username, args.role, args.password, get_settings())
    except MaintiDocError as exc:
        print(f"ERREUR : {exc}")
        return 1
    path = get_settings().auth_users_path
    print(f"Utilisateur '{args.username}' ({args.role}) enregistré dans {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
