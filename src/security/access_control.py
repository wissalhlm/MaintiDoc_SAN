from __future__ import annotations

from typing import Any, Iterable

from config.domain import map_groups_to_roles
from src.common.models import DocumentRecord, UserRole
from src.security.authentication import AuthenticatedUser

ADMIN_ROLES = {"admin", "administrateur"}


def document_visible_to_user(document: DocumentRecord, user: AuthenticatedUser | None) -> bool:
    if user is None:
        return False
    if user.role == UserRole.ADMIN:
        return True
    roles = {r.lower() for r in document.access_roles}
    # Fail-closed : un document sans rôle valide n'est accessible à personne.
    if not roles:
        return False
    return user.role.value in roles


def filter_documents(documents: list[DocumentRecord], user: AuthenticatedUser | None) -> list[DocumentRecord]:
    return [d for d in documents if document_visible_to_user(d, user)]


# ---------------------------------------------------------------- affichage --
def _norm_roles(roles: Iterable[str] | None) -> set[str]:
    return {str(r).strip().lower() for r in (roles or []) if str(r).strip()}


def evidence_visible_to_roles(access_groups: Iterable[str] | None,
                              access_roles: Iterable[str] | None,
                              user_roles: Iterable[str] | None) -> bool:
    """Contrôle d'accès à l'AFFICHAGE d'une preuve (citations, images, extraits).

    Défense en profondeur : le retrieval filtre déjà dans Qdrant, mais la
    couche présentation revérifie avant d'afficher le contenu.
    - admin -> tout visible ;
    - pas de restriction déclarée (ni groupe ni rôle) -> visible
      (le document a été indexé avec les rôles par défaut) ;
    - sinon -> intersection requise entre les rôles dérivés des groupes
      (mapping domain.yaml) et les rôles de l'utilisateur.
    """
    user = _norm_roles(user_roles)
    if user & ADMIN_ROLES:
        return True
    groups = _norm_roles(access_groups)
    roles = _norm_roles(access_roles)
    if not groups and not roles:
        return True
    allowed = set(roles)
    if groups:
        allowed |= set(map_groups_to_roles(sorted(groups)))
    return bool(allowed & user)


def filter_candidates_for_display(candidates: Iterable[Any],
                                  user_roles: Iterable[str] | None) -> list[Any]:
    """Filtre les SearchCandidate (ou dicts) avant affichage UI."""
    out = []
    for c in candidates or []:
        if isinstance(c, dict):
            groups = c.get("access_groups") or []
            roles = c.get("access_roles") or []
        else:
            groups = getattr(c, "access_groups", []) or []
            roles = getattr(c, "access_roles", []) or []
        if evidence_visible_to_roles(groups, roles, user_roles):
            out.append(c)
    return out
