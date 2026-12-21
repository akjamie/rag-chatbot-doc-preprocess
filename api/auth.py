"""Pluggable authentication & role-based access control (demo | oidc)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional

import httpx
import jwt
from fastapi import Depends, Header, HTTPException, status


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    role: str  # "admin" | "member"
    auth_mode: str
    email: Optional[str] = None
    name: Optional[str] = None


def get_auth_mode() -> str:
    mode = os.getenv("AUTH_MODE", "demo").strip().lower()
    return mode if mode in {"demo", "oidc"} else "demo"


def _admin_groups() -> set[str]:
    raw = os.getenv("OIDC_ADMIN_GROUPS", "admin,rag-admins")
    return {g.strip().lower() for g in raw.split(",") if g.strip()}


@lru_cache(maxsize=4)
def _fetch_oidc_discovery(issuer: str) -> Dict[str, Any]:
    url = issuer.rstrip("/") + "/.well-known/openid-configuration"
    resp = httpx.get(url, timeout=5.0)
    resp.raise_for_status()
    return resp.json()


@lru_cache(maxsize=4)
def _get_jwk_client(jwks_url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(jwks_url)


def get_auth_config() -> Dict[str, Any]:
    mode = get_auth_mode()
    if mode != "oidc":
        return {
            "auth_mode": "demo",
            "oidc_enabled": False,
            "roles": ["member", "admin"],
        }

    issuer = os.getenv("OIDC_ISSUER", "").strip()
    client_id = os.getenv("OIDC_CLIENT_ID", "").strip()
    auth_endpoint = os.getenv("OIDC_AUTHORIZATION_ENDPOINT", "").strip()
    token_endpoint = os.getenv("OIDC_TOKEN_ENDPOINT", "").strip()
    jwks_url = os.getenv("OIDC_JWKS_URL", "").strip()

    if issuer and (not auth_endpoint or not token_endpoint or not jwks_url):
        try:
            meta = _fetch_oidc_discovery(issuer)
            auth_endpoint = auth_endpoint or meta.get("authorization_endpoint", "")
            token_endpoint = token_endpoint or meta.get("token_endpoint", "")
            jwks_url = jwks_url or meta.get("jwks_uri", "")
        except Exception:
            pass

    return {
        "auth_mode": "oidc",
        "oidc_enabled": True,
        "issuer": issuer,
        "client_id": client_id,
        "authorization_endpoint": auth_endpoint,
        "token_endpoint": token_endpoint,
        "scopes": os.getenv("OIDC_SCOPES", "openid profile email"),
        "roles": ["member", "admin"],
    }


def _extract_role_from_claims(claims: Dict[str, Any]) -> str:
    candidates: List[str] = []
    for key in ("groups", "roles"):
        val = claims.get(key)
        if isinstance(val, list):
            candidates.extend(str(v).lower() for v in val)
        elif isinstance(val, str):
            candidates.append(val.lower())
    realm_access = claims.get("realm_access")
    if isinstance(realm_access, dict) and isinstance(realm_access.get("roles"), list):
        candidates.extend(str(v).lower() for v in realm_access["roles"])
    if claims.get("role"):
        candidates.append(str(claims["role"]).lower())

    return "admin" if _admin_groups().intersection(candidates) else "member"


def get_current_user(
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_user_id: Optional[str] = Header(None, alias="X-User-Id"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role"),
) -> AuthUser:
    mode = get_auth_mode()
    if mode == "demo":
        uid = (x_user_id or "demo-user").strip() or "demo-user"
        raw_role = (x_user_role or "admin").strip().lower()
        role = raw_role if raw_role in {"admin", "member"} else "member"
        return AuthUser(user_id=uid, role=role, auth_mode="demo")

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token in OIDC mode.",
        )

    token = authorization.split(" ", 1)[1].strip()
    issuer = os.getenv("OIDC_ISSUER", "").strip()
    raw_audience = os.getenv("OIDC_AUDIENCE", "").strip() or os.getenv("OIDC_CLIENT_ID", "").strip()
    audiences = [a.strip() for a in raw_audience.split(",") if a.strip()]
    jwks_url = os.getenv("OIDC_JWKS_URL", "").strip()

    if not jwks_url and issuer:
        try:
            jwks_url = _fetch_oidc_discovery(issuer).get("jwks_uri", "")
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"OIDC discovery failed: {exc}",
            ) from exc

    if not jwks_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OIDC JWKS URL is not configured.",
        )

    try:
        signing_key = _get_jwk_client(jwks_url).get_signing_key_from_jwt(token)
        decode_kwargs: Dict[str, Any] = {
            "algorithms": ["RS256", "RS384", "RS512", "ES256", "ES384"],
            "options": {"verify_aud": bool(audiences)},
        }
        if audiences:
            decode_kwargs["audience"] = audiences if len(audiences) > 1 else audiences[0]
        if issuer:
            decode_kwargs["issuer"] = issuer
        claims = jwt.decode(token, signing_key.key, **decode_kwargs)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid OIDC token: {exc}",
        ) from exc

    uid = str(claims.get("sub") or "")
    if not uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="OIDC token missing sub claim.",
        )
    role = _extract_role_from_claims(claims)
    display_name = claims.get("name") or claims.get("preferred_username") or claims.get("email") or uid
    return AuthUser(
        user_id=uid,
        role=role,
        auth_mode="oidc",
        email=claims.get("email"),
        name=display_name,
    )


def require_admin(user: AuthUser = Depends(get_current_user)) -> AuthUser:
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role is required for this operation.",
        )
    return user
