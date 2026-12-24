# rag-chatbot-doc-preprocess

Document ingestion, chunking, embedding, and retrieval playground backend (`port 8001`) for the `rag-chatbot` workspace.

> **Status**: Internal Pilot / POC (`v2.1.0`).

## What It Does
- Parses and chunks documents (`csv`, `pdf`, `text`, `json`, `docx`, `web_page`, `confluence`).
- Uses PostgreSQL to track indexing status so already-indexed files are skipped.
- Generates **BGE-M3** embeddings (dense + sparse hybrid indexing) and stores vectors in **Qdrant**.
- Extracts entities/chunks into **Neo4j** for GraphRAG queries.
- Provides a retrieval **Playground API** with `0–1` normalized rerank scores and `O(1)` document details.
- Supports `AUTH_MODE=demo | oidc` (`GET /auth/me`, multi-audience `OIDC_AUDIENCE` validation, admin RBAC on write/delete/metadata endpoints).

## Environment Variables
Copy `.env.example` to `.env` and fill in your real credentials (**never commit secrets**):

```powershell
Copy-Item .env.example .env
```

Infrastructure (`postgres`, `redis`, `qdrant`, `neo4j`, optional `keycloak`) is managed in the sibling **`rag-chatbot/docker-compose.yml`**.

## Database Initialization
Run the initialization SQL files under `config/db/`.

## Run & Test
```powershell
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001
venv\Scripts\python.exe -m pytest tests -q
```

## Current Limitations
- Runs BGE-M3 embedding in-process on CPU (shared with FastAPI).
- Must use the same embedding model (`BAAI/bge-m3`) as `rag-chatbot` so index and query vectors stay in the same coordinate space.
- Database schema changes are managed via SQL scripts (no Alembic migrations yet).
