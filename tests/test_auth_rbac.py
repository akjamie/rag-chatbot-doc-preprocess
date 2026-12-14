"""Unit tests for pluggable demo/oidc auth and admin/member RBAC."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from api.auth import AuthUser, get_auth_config, get_current_user, require_admin


def test_demo_auth_defaults_to_admin(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "demo")
    cfg = get_auth_config()
    assert cfg["auth_mode"] == "demo"
    assert cfg["oidc_enabled"] is False

    user = get_current_user(authorization=None, x_user_id="alice", x_user_role=None)
    assert user == AuthUser(user_id="alice", role="admin", auth_mode="demo")


def test_demo_auth_member_blocked_by_require_admin(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "demo")
    member = get_current_user(authorization=None, x_user_id="bob", x_user_role="member")
    assert member.role == "member"

    with pytest.raises(HTTPException) as exc:
        require_admin(member)
    assert exc.value.status_code == 403


def test_oidc_mode_requires_bearer_token(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.example.com")
    monkeypatch.setenv("OIDC_CLIENT_ID", "rag-studio")
    monkeypatch.setenv("OIDC_JWKS_URL", "https://idp.example.com/.well-known/jwks.json")

    with pytest.raises(HTTPException) as exc:
        get_current_user(authorization=None, x_user_id="spoof", x_user_role="admin")
    assert exc.value.status_code == 401
