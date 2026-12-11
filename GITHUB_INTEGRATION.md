# AutoOps AI — Phase 13.1: GitHub Integration & Repository Ingestion

## 1. Architecture Overview
- **Credential Security (`backend/security/crypto.py`):** GitHub Personal Access Tokens are validated via `GET /user` and encrypted at rest using `cryptography.fernet.Fernet` (AES-128-CBC + HMAC-SHA256) keyed from `AUTOOPS_ENCRYPTION_KEY` (mandatory in production). Plaintext tokens are never persisted, logged, or returned by any API.
- **GitHub REST Client (`backend/workflows/github_client.py`):** Read-only GitHub REST API v3 client with bounded timeouts (`AUTOOPS_GITHUB_REQUEST_TIMEOUT` / 15s default), rate-limit detection (`403`/`429` + `Retry-After`), and structured error mapping.
- **Ingestion Pipeline (`backend/workflows/github_ingestion_service.py`):** Fetches branch commit trees, honors `.gitignore` and strict security/size filters, sanitizes source content via `sanitize_untrusted_text()`, and indexes chunks into project-scoped `InMemoryVectorStore` JSON files (`AUTOOPS_RAG_INDEX_ROOT/{project_id}/{repository_id}/index.json`) via Phase 7 `RAGIndexingPipeline`.
- **AI Workflow Integration (`backend/workflows/investigation_service.py`):** Investigations automatically retrieve top-K evidence chunks from both local `AuthorizedWorkspace` directories and indexed project GitHub repositories.

## 2. Required GitHub Credentials & Permissions
Use a **Fine-Grained Personal Access Token** scoped only to target repositories with minimum read-only permissions:
- **Repository Permissions:** `Contents: Read-only`, `Metadata: Read-only`

## 3. Filtering & Ingestion Limits
- **Max File Size:** `512 KB` (`github_max_file_size_bytes`)
- **Max Repository Ingestion Size:** `10 MB` (`github_max_repo_size_bytes`)
- **Max Files per Ingestion:** `200` (`github_max_files_per_ingestion`)
- **Excluded:** `.env`, `.env.*` (except `.env.example`), `.pem`/`.key`/certificate files, binary files, `node_modules/`, `.git/`, `__pycache__/`, `.venv/`, `dist/`, `build/`, and `.gitignore` patterns.

## 4. API Endpoints
- `POST /api/v1/github/connect` — Validate and store encrypted GitHub token.
- `GET /api/v1/github/connection` — Get connection status (`token_hint`, `github_login`, `scopes`).
- `DELETE /api/v1/github/connection` — Revoke connection and clear encrypted token.
- `GET /api/v1/github/repositories` — List/search accessible GitHub repositories.
- `GET /api/v1/github/repositories/{owner}/{repo}/branches` — List branches.
- `POST /api/v1/projects/{project_id}/repositories` — Associate repository & branch with a project.
- `GET /api/v1/projects/{project_id}/repositories` — List project repositories.
- `GET /api/v1/projects/{project_id}/repositories/{repository_id}` — Get repository ingestion status.
- `POST /api/v1/projects/{project_id}/repositories/{repository_id}/ingest` — Ingest or re-index repository (`force_reindex`).
- `GET /api/v1/projects/{project_id}/repositories/{repository_id}/files` — List indexed file records.

## 5. Testing & Limitations
- Automated backend (`tests/test_github_repository_ingestion.py`) and frontend (`frontend/src/test/githubIntegration.test.tsx`) tests verify the integration using deterministic mocked GitHub REST API responses.
- **Live GitHub Verification:** Not executed in offline tests; requires a real user-supplied fine-grained PAT and network access to `https://api.github.com`.
