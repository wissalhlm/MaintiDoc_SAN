from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import bcrypt

from config.settings import Settings, get_settings
from src.common.exceptions import SecurityError
from src.common.models import UserRole
from src.utils.helpers import read_json


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: UserRole
    display_name: str

    @property
    def roles(self) -> list[str]:
        return [self.role.value]


# ---------- politique de mot de passe ----------
_MIN_PASSWORD_LEN = 12
_MAX_PASSWORD_LEN = 128
_COMMON_PASSWORDS = {
    "password", "password123", "maintidoc", "maintidoc-admin", "maintidoc-tech",
    "admin123456", "123456789012", "qwerty123456",
}


def _validate_password(password: str, username: str) -> None:
    if not password or len(password) < _MIN_PASSWORD_LEN:
        raise SecurityError(f"Le mot de passe doit contenir au moins {_MIN_PASSWORD_LEN} caractères.")
    if len(password) > _MAX_PASSWORD_LEN:
        raise SecurityError(f"Le mot de passe est trop long (max {_MAX_PASSWORD_LEN}).")
    if not any(c.isalpha() for c in password) or not any(c.isdigit() for c in password):
        raise SecurityError("Le mot de passe doit contenir au moins une lettre et un chiffre.")
    if password.strip().lower() == (username or "").strip().lower():
        raise SecurityError("Le mot de passe ne doit pas être identique au nom d'utilisateur.")
    if password.strip().lower() in _COMMON_PASSWORDS:
        raise SecurityError("Mot de passe trop courant : choisissez-en un autre.")


# ---------- limitation des tentatives de connexion ----------
_MAX_FAILED_ATTEMPTS = 5
_LOCK_SECONDS = 600
_LOGIN_STATE: dict[str, dict] = {}


def _throttle_key(username: str) -> str:
    return (username or "").strip().lower() or "anonymous"


def _check_throttle(key: str) -> None:
    state = _LOGIN_STATE.get(key)
    if not state:
        return
    lock_until = float(state.get("lock_until") or 0.0)
    if lock_until and time.time() < lock_until:
        wait = int(lock_until - time.time()) + 1
        raise SecurityError(f"Trop de tentatives échouées. Réessayez dans {wait} s.")
    if lock_until and time.time() >= lock_until:
        _LOGIN_STATE.pop(key, None)


def _record_failure(key: str) -> None:
    state = _LOGIN_STATE.setdefault(key, {"failures": 0, "lock_until": 0.0})
    state["failures"] = int(state.get("failures", 0)) + 1
    if state["failures"] >= _MAX_FAILED_ATTEMPTS:
        state["lock_until"] = time.time() + _LOCK_SECONDS


def _clear_throttle(key: str) -> None:
    _LOGIN_STATE.pop(key, None)


def reset_login_throttle() -> None:
    """Réinitialise le verrouillage (tests / administration)."""
    _LOGIN_STATE.clear()


# ---------- utilisateurs ----------
def _users_path(settings: Settings) -> Path:
    return settings.auth_users_path


def _load_users(settings: Settings) -> dict[str, dict]:
    path = _users_path(settings)
    if not path.exists():
        raise SecurityError(
            "Aucun utilisateur configuré. Générez-en un avec : "
            ".venv\\Scripts\\python.exe scripts\\hash_password.py <user> <admin|technician> <motdepasse>"
        )
    try:
        data = read_json(path)
    except Exception as exc:
        raise SecurityError(f"Fichier d'utilisateurs illisible : {exc}") from exc
    users = data.get("users") if isinstance(data, dict) else None
    if not isinstance(users, dict) or not users:
        raise SecurityError("Fichier d'utilisateurs vide ou invalide.")
    return users


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def save_user(username: str, role: str, password: str, settings: Settings | None = None) -> None:
    """Crée ou met à jour un utilisateur (hash bcrypt uniquement)."""
    settings = settings or get_settings()
    if role not in {UserRole.ADMIN.value, UserRole.TECHNICIAN.value}:
        raise SecurityError("Rôle invalide : seuls 'admin' et 'technician' sont autorisés.")
    username = (username or "").strip()
    if not username:
        raise SecurityError("Nom d'utilisateur vide.")
    _validate_password(password, username)
    path = _users_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {"users": {}}
    if path.exists():
        try:
            existing = read_json(path)
            if isinstance(existing, dict) and isinstance(existing.get("users"), dict):
                data = existing
        except Exception:
            pass
    data["users"][username] = {
        "role": role,
        "password_hash": hash_password(password),
        "display_name": username,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def authenticate(username: str, password: str, settings: Settings | None = None) -> AuthenticatedUser:
    settings = settings or get_settings()
    key = (username or "").strip()
    throttle = _throttle_key(key)
    _check_throttle(throttle)
    try:
        users = _load_users(settings)
        record = users.get(key)
        if not isinstance(record, dict):
            raise SecurityError("Identifiants invalides.")
        password_hash = record.get("password_hash")
        if not password_hash:
            raise SecurityError("Identifiants invalides.")
        try:
            ok = bcrypt.checkpw((password or "").encode("utf-8"), password_hash.encode("utf-8"))
        except Exception:
            ok = False
        if not ok:
            raise SecurityError("Identifiants invalides.")
        try:
            role = UserRole(record.get("role"))
        except Exception:
            raise SecurityError("Rôle utilisateur invalide.")
        if role == UserRole.READER:
            raise SecurityError("Rôle non autorisé dans cette application.")
    except SecurityError:
        _record_failure(throttle)
        raise
    _clear_throttle(throttle)
    return AuthenticatedUser(username=key, role=role, display_name=record.get("display_name") or key)


def get_user_by_username(username: str, settings: Settings | None = None) -> AuthenticatedUser | None:
    """Recharge l'utilisateur depuis auth_users.json (rôle toujours à jour).

    Utilisé par l'API à chaque requête : le jeton ne transporte que le
    username, le rôle est relu à chaque appel pour refléter les révocations
    et changements de rôle sans attendre l'expiration du jeton.
    """
    settings = settings or get_settings()
    key = (username or "").strip()
    if not key:
        return None
    try:
        record = _load_users(settings).get(key)
    except SecurityError:
        return None
    if not isinstance(record, dict):
        return None
    try:
        role = UserRole(record.get("role"))
    except Exception:
        return None
    if role == UserRole.READER:
        return None
    return AuthenticatedUser(username=key, role=role, display_name=record.get("display_name") or key)


# ---------- sessions ----------
def _session_ttl_seconds(settings: Settings) -> float:
    return max(0.0, float(settings.session_ttl_minutes)) * 60.0


def current_user_from_session(session_state: dict, settings: Settings | None = None) -> AuthenticatedUser | None:
    data = session_state.get("maintidoc_user")
    if not data:
        return None
    settings = settings or get_settings()
    created_at = data.get("created_at")
    # Sans horodatage de création, la session n'est pas fiable : on force une reconnexion.
    if created_at is None:
        session_state.pop("maintidoc_user", None)
        return None
    try:
        age = time.time() - float(created_at)
    except (TypeError, ValueError):
        session_state.pop("maintidoc_user", None)
        return None
    if age < 0 or age > _session_ttl_seconds(settings):
        session_state.pop("maintidoc_user", None)
        return None
    try:
        return AuthenticatedUser(username=data["username"], role=UserRole(data["role"]), display_name=data.get("display_name", data["username"]))
    except Exception:
        return None


def login_user(session_state: dict, username: str, password: str, settings: Settings | None = None) -> AuthenticatedUser:
    user = authenticate(username, password, settings)
    session_state["maintidoc_user"] = {
        "username": user.username,
        "role": user.role.value,
        "display_name": user.display_name,
        "created_at": time.time(),
    }
    return user


def logout_user(session_state: dict) -> None:
    session_state.pop("maintidoc_user", None)
