import time

import pytest

from src.common.exceptions import SecurityError
from src.common.models import DocumentRecord, UserRole
from src.security.access_control import document_visible_to_user, filter_documents
from src.security.authentication import (
    AuthenticatedUser,
    authenticate,
    current_user_from_session,
    login_user,
    reset_login_throttle,
    save_user,
)
from src.security.authorization import has_permission, require_permission


def _seed(tmp_settings):
    save_user("admin", "admin", "admin-pass-123", tmp_settings)
    save_user("tech", "technician", "tech-pass-123", tmp_settings)


def test_authenticate_hashed_users(tmp_settings):
    _seed(tmp_settings)
    admin = authenticate("admin", "admin-pass-123", tmp_settings)
    assert admin.role == UserRole.ADMIN
    tech = authenticate("tech", "tech-pass-123", tmp_settings)
    assert tech.role == UserRole.TECHNICIAN
    with pytest.raises(SecurityError):
        authenticate("admin", "wrong", tmp_settings)
    with pytest.raises(SecurityError):
        authenticate("unknown", "admin-pass-123", tmp_settings)


def test_no_plaintext_password_required(tmp_settings):
    _seed(tmp_settings)
    assert not hasattr(tmp_settings, "admin_password")


def test_rbac_two_roles(tmp_settings):
    _seed(tmp_settings)
    admin = authenticate("admin", "admin-pass-123", tmp_settings)
    tech = authenticate("tech", "tech-pass-123", tmp_settings)
    assert has_permission(admin, "documents:delete")
    assert has_permission(admin, "tickets:approve")
    assert has_permission(admin, "evaluation:run")
    assert has_permission(admin, "settings:manage")
    assert has_permission(tech, "documents:read")
    assert has_permission(tech, "tickets:propose")
    assert not has_permission(tech, "documents:index")
    assert not has_permission(tech, "documents:delete")
    assert not has_permission(tech, "tickets:approve")
    assert not has_permission(tech, "evaluation:run")
    assert not has_permission(tech, "settings:manage")
    with pytest.raises(SecurityError):
        require_permission(tech, "tickets:approve")


def test_reader_role_rejected(tmp_settings):
    save_user("reader", "technician", "reader-pass-123", tmp_settings)  # technician only
    with pytest.raises(SecurityError):
        save_user("bad", "reader", "reader-pass-123", tmp_settings)


def test_document_access_control(tmp_settings):
    tech = AuthenticatedUser(username="tech", role=UserRole.TECHNICIAN, display_name="Tech")
    open_doc = DocumentRecord(document_id="D1", file_name="a.pdf", sha256="a" * 64,
                              source_path="a.pdf", access_roles=["admin", "technician"])
    admin_doc = DocumentRecord(document_id="D2", file_name="b.pdf", sha256="b" * 64,
                               source_path="b.pdf", access_roles=["admin"])
    assert document_visible_to_user(open_doc, tech)
    assert not document_visible_to_user(admin_doc, tech)
    assert filter_documents([open_doc, admin_doc], tech) == [open_doc]


def test_document_without_access_roles_is_hidden(tmp_settings):
    tech = AuthenticatedUser(username="tech", role=UserRole.TECHNICIAN, display_name="Tech")
    no_role_doc = DocumentRecord(document_id="D3", file_name="c.pdf", sha256="c" * 64,
                                 source_path="c.pdf", access_roles=[])
    assert not document_visible_to_user(no_role_doc, tech)
    assert filter_documents([no_role_doc], tech) == []


def test_session_ttl_expiry(tmp_settings):
    _seed(tmp_settings)
    state = {}
    user = login_user(state, "admin", "admin-pass-123", tmp_settings)
    assert current_user_from_session(state, tmp_settings) == user
    state["maintidoc_user"]["created_at"] = time.time() - 100000
    assert current_user_from_session(state, tmp_settings) is None
    assert "maintidoc_user" not in state


def test_session_requires_creation_timestamp(tmp_settings):
    state = {"maintidoc_user": {"username": "admin", "role": "admin", "display_name": "admin"}}
    assert current_user_from_session(state, tmp_settings) is None
    assert "maintidoc_user" not in state


def test_login_throttle_locks_after_failures(tmp_settings):
    reset_login_throttle()
    save_user("lockuser", "technician", "lock-pass-12345", tmp_settings)
    for _ in range(5):
        with pytest.raises(SecurityError):
            authenticate("lockuser", "bad-pass-12345", tmp_settings)
    with pytest.raises(SecurityError):
        authenticate("lockuser", "lock-pass-12345", tmp_settings)
    reset_login_throttle()
    assert authenticate("lockuser", "lock-pass-12345", tmp_settings).username == "lockuser"


def test_password_policy(tmp_settings):
    for pwd in ["short", "onlyletters", "123456789012", "maintidoc-admin"]:
        with pytest.raises(SecurityError):
            save_user("poluser", "technician", pwd, tmp_settings)
