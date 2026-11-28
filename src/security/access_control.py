from __future__ import annotations

from src.common.models import DocumentRecord, UserRole
from src.security.authentication import AuthenticatedUser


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
