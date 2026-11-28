from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.security.authentication import save_user
from src.utils.helpers import write_json


def _password(env_name: str) -> tuple[str, bool]:
    value = (os.environ.get(env_name) or "").strip()
    if value:
        return value, False
    # Génère un mot de passe conforme à la politique (>=12, lettre + chiffre, non courant).
    return f"MaintiDoc-{secrets.token_hex(8)}", True


def main() -> int:
    settings = get_settings()
    path = settings.auth_users_path
    if path.exists():
        print(f"Authentification déjà provisionnée : {path}")
        return 0

    path.parent.mkdir(parents=True, exist_ok=True)
    admin_password, admin_generated = _password("MAINTIDOC_ADMIN_PASSWORD")
    tech_password, tech_generated = _password("MAINTIDOC_TECH_PASSWORD")

    save_user("admin", "admin", admin_password, settings)
    save_user("technician", "technician", tech_password, settings)

    if admin_generated or tech_generated:
        creds = path.parent / "bootstrap_credentials.txt"
        lines = []
        if admin_generated:
            lines.append(f"admin={admin_password}")
        if tech_generated:
            lines.append(f"technician={tech_password}")
        creds.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            os.chmod(creds, 0o600)
        except OSError:
            pass
        print(f"Comptes initiaux créés. Identifiants générés dans {creds} (à changer immédiatement).")
    else:
        print("Comptes initiaux créés depuis MAINTIDOC_ADMIN_PASSWORD / MAINTIDOC_TECH_PASSWORD.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
