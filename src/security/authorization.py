from __future__ import annotations

from src.common.exceptions import SecurityError
from src.common.models import UserRole
from src.security.authentication import AuthenticatedUser


PERMISSIONS = {
    UserRole.ADMIN: {
        "documents:read", "documents:index", "documents:delete",
        "tickets:read", "tickets:propose", "tickets:approve",
        "evaluation:run", "settings:manage",
    },
    UserRole.TECHNICIAN: {
        "documents:read",
        "tickets:read", "tickets:propose",
    },
}


def has_permission(user: AuthenticatedUser, permission: str) -> bool:
    return permission in PERMISSIONS.get(user.role, set())


def require_permission(user: AuthenticatedUser | None, permission: str) -> AuthenticatedUser:
    if user is None:
        raise SecurityError("Authentification requise.")
    if not has_permission(user, permission):
        raise SecurityError(f"Permission refusée : {permission}")
    return user
