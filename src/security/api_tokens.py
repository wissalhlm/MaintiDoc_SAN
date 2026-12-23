"""Jetons d'accès API MaintiDoc (HMAC-SHA256).

Format : ``base64url(payload_json).hex_hmac_sha256``. Le payload ne contient
que l'identité (``sub``) et les dates (``iat``/``exp``) — le rôle n'est JAMAIS
embarqué : il est relu depuis auth_users.json à chaque requête
(voir ``get_user_by_username``), ce qui rend la révocation et les changements
de rôle effectifs immédiatement.

Secret : MAINTIDOC_API_TOKEN_SECRET (obligatoire pour émettre des jetons).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from config.settings import Settings
from src.common.exceptions import SecurityError


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _secret(settings: Settings) -> str:
    return (getattr(settings, "api_token_secret", "") or "").strip()


def issue_api_token(username: str, settings: Settings) -> str:
    """Émet un jeton signé pour ``username`` après authentification réussie."""
    secret = _secret(settings)
    if not secret:
        raise SecurityError("API_TOKEN_SECRET non configuré : émission de jeton impossible.")
    sub = (username or "").strip()
    if not sub:
        raise SecurityError("Nom d'utilisateur vide.")
    now = int(time.time())
    ttl = max(60, int(getattr(settings, "api_token_ttl_seconds", 28800) or 28800))
    payload = {"sub": sub, "iat": now, "exp": now + ttl}
    body = _b64e(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_api_token(token: str, settings: Settings) -> str | None:
    """Vérifie signature + expiration ; retourne le username ou None."""
    secret = _secret(settings)
    token = (token or "").strip()
    if not secret or not token or "." not in token:
        return None
    try:
        body, sig = token.rsplit(".", 1)
        expected = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig.strip().lower(), expected):
            return None
        payload = json.loads(_b64d(body).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        if float(payload.get("exp") or 0) <= time.time():
            return None
        sub = str(payload.get("sub") or "").strip()
        return sub or None
    except Exception:  # noqa: BLE001 — tout jeton malformé est rejeté
        return None
