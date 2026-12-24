# Changelog

## [2.1.0] - 2026-12-24

### Added
- **Environment Template**: Added secret-free `.env.example` aligned with the shared `v2.1.0` stack.

## [2.0.0] - 2026-12-21

### Added
- **OIDC Profile Endpoint**: Added `GET /auth/me` returning verified `AuthUser` identity (`user_id`, `name`, `email`, `role`, `auth_mode`).
- **Native BGE-M3 Hybrid Indexing & Rerank**: Enabled native dense + sparse indexing, reranker scoring normalized to `0-1`, and `O(1)` document details endpoint.
- **Pluggable Auth (`demo` | `oidc`)**: Added multi-audience `OIDC_AUDIENCE` validation, mandatory `sub` claim enforcement, and admin RBAC for document write/delete/metadata endpoints.

### Fixed
- Deduplicated identical chunks in Playground search results.
