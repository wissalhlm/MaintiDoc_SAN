"""Jeton d'approbation humaine pour create_repair_order (serveur MCP).

Le jeton est un HMAC-SHA256 lié à l'utilisateur ET au hash exact du contenu
(vehicle_id, title, description). Toute modification du contenu ou un jeton
émis pour un autre utilisateur est rejeté côté serveur.

Le secret provient de MAINTIDOC_APPROVAL_HMAC_SECRET (obligatoire hors dev).
"""
from __future__ import annotations

import hashlib
import hmac


def canonical_content(vehicle_id: str, title: str, description: str) -> str:
    """Forme canonique du contenu approuvé (espaces normalisés)."""
    return "|".join(
        [
            (vehicle_id or "").strip().upper(),
            " ".join((title or "").split()).lower(),
            " ".join((description or "").split()).lower(),
        ]
    )


def content_hash(vehicle_id: str, title: str, description: str) -> str:
    return hashlib.sha256(canonical_content(vehicle_id, title, description).encode("utf-8")).hexdigest()


def issue_approval_token(user_id: str, vehicle_id: str, title: str, description: str, secret: str) -> str:
    """Émet un jeton après validation humaine (appelé par l'application, jamais par l'agent)."""
    if not secret:
        raise ValueError("MAINTIDOC_APPROVAL_HMAC_SECRET non configuré.")
    message = f"{(user_id or '').strip()}|{content_hash(vehicle_id, title, description)}"
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_approval_token(token: str, user_id: str, vehicle_id: str, title: str, description: str, secret: str) -> bool:
    if not token or not secret or not user_id:
        return False
    expected = issue_approval_token(user_id, vehicle_id, title, description, secret)
    return hmac.compare_digest(str(token).strip(), expected)
