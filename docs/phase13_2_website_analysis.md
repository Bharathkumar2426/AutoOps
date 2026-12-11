# AutoOps AI — Phase 13.2: Website URL Analysis & Application Discovery

## Overview

Phase 13.2 adds project-scoped public website URL registration, SSRF-hardened crawling, structured HTML/SPA discovery, RAG indexing, and investigation context integration to **AutoOps AI – Intelligent Software Engineering Platform**.

## Architecture & Data Flow

1. **Registration & Normalization** (`WebsiteAnalysisService.register_website`):
   - Validates `http://` and `https://` URLs, strips fragments, normalizes host/default port, and enforces per-project uniqueness (`uq_project_websites_project_url`).
   - Rejects localhost, private/reserved IPs, cloud metadata endpoints, embedded credentials, and non-80/443 ports.
2. **Background Discovery & Crawling** (`WebsiteAnalysisExecutor` + `WebsiteAnalysisService.execute_analysis_run`):
   - Runs asynchronously via `ThreadPoolExecutor` (`app.state.website_executor`), transitioning `WebsiteAnalysisRun` through `queued -> running -> completed | failed`.
   - Checks `robots.txt` (`Disallow` rules & `Sitemap:` directives) and `sitemap.xml` when enabled.
   - Executes bounded BFS crawling with configurable `max_pages`, `max_depth`, `max_concurrent_requests`, `domain_delay_seconds`, `max_redirects`, `max_response_bytes`, and transient retries.
3. **Structured Extraction** (`website_discovery.py`):
   - Uses Python stdlib `HTMLParser` + `xml.etree.ElementTree` (zero extra browser/HTML dependencies).
   - Extracts title, meta description, canonical URL, headings (`h1`–`h4`), `<nav>` items, internal/external links, `<img alt>`, `<form>` metadata (read-only, never submitted), JSON-LD, and `__NEXT_DATA__` hydration props.
   - Classifies pages (`landing`, `authentication`, `dashboard`, `documentation`, `contact`, `pricing`, `api_reference`, `spa_shell`, `general`) and detects public technology indicators strictly from observed evidence.
   - Sanitizes all extracted text with `sanitize_untrusted_text(..., neutralize_delimiters=True)` before persistence and RAG indexing.
4. **AI & RAG Integration**:
   - Indexes sanitized page documents into project-scoped vector stores at `<rag_index_root>/<project_id>/websites/<website_id>/index.json`.
   - Uses `resolve_embedding_model(index_path=...)` and enforces strict dimension/model compatibility checks without silently falling back to mock embeddings in production.
   - `InvestigationOrchestrationService._gather_project_evidence()` retrieves website chunks via `retrieve_project_website_context()`, attributing evidence with `website:<page_url>#<chunk_id>` (`source_type="website"`).

## SSRF Security Design (`backend/workflows/website_security.py`)

- **Scheme & Port Restriction:** Only `http` and `https` on ports `80` and `443` are permitted.
- **IP & Hostname Blocking:** Rejects `localhost`, `*.local`, `*.internal`, `*.arpa`, `host.docker.internal`, `metadata.google.internal`, loopback (`127.0.0.0/8`, `::1`), private RFC1918 (`10/8`, `172.16/12`, `192.168/16`), CGNAT (`100.64/10`), link-local/cloud metadata (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`), multicast, and reserved ranges.
- **DNS Pinning:** Resolves DNS via `socket.getaddrinfo`, validates every returned IP, and connects TCP directly to the pinned IP while preserving TLS SNI (`_PinnedHTTPSConnection`), preventing DNS rebinding.
- **Redirect Re-validation:** Follows redirects manually up to `website_max_redirects`, re-validating every `Location` target before connecting.
- **Header Isolation:** Never forwards AutoOps `Authorization` or `Cookie` headers to external websites.

## Database Models & Migration

- Migration: `d9e4a1b2c3f4_website_url_analysis.py` (revises `c4d8f912a301`).
- Tables: `project_websites`, `website_analysis_runs`, `website_pages`.
- Cross-project boundary integrity enforced in `backend/db/models/__init__.py`.

## API Endpoints (`/api/v1`)

| Method | Path | Permission | Purpose |
| --- | --- | --- | --- |
| `POST` | `/projects/{project_id}/websites` | `WORKSPACE_MANAGE` | Register website URL |
| `GET` | `/projects/{project_id}/websites` | `PROJECT_READ` | List project websites |
| `GET` | `/projects/{project_id}/websites/{website_id}` | `PROJECT_READ` | Get website details |
| `DELETE` | `/projects/{project_id}/websites/{website_id}` | `WORKSPACE_MANAGE` | Remove website & its RAG index |
| `POST` | `/projects/{project_id}/websites/{website_id}/analyze` | `WORKSPACE_MANAGE` | Start or re-run analysis (`202`) |
| `GET` | `/projects/{project_id}/websites/{website_id}/analyses` | `PROJECT_READ` | List analysis history |
| `GET` | `/projects/{project_id}/websites/{website_id}/analyses/{analysis_id}` | `PROJECT_READ` | Get analysis status & summary |
| `GET` | `/projects/{project_id}/websites/{website_id}/pages` | `PROJECT_READ` | List discovered pages |

## Configuration Settings

- `AUTOOPS_WEBSITE_MAX_PAGES` (default `20`)
- `AUTOOPS_WEBSITE_MAX_DEPTH` (default `2`)
- `AUTOOPS_WEBSITE_REQUEST_TIMEOUT_SECONDS` (default `10.0`)
- `AUTOOPS_WEBSITE_MAX_RESPONSE_BYTES` (default `2097152`)
- `AUTOOPS_WEBSITE_MAX_CONCURRENT_REQUESTS` (default `3`)
- `AUTOOPS_WEBSITE_MAX_REDIRECTS` (default `5`)
- `AUTOOPS_WEBSITE_DOMAIN_DELAY_SECONDS` (default `0.2`)
- `AUTOOPS_WEBSITE_MAX_RETRIES` (default `1`)
- `AUTOOPS_WEBSITE_ALLOW_SUBDOMAINS` (default `true`)
- `AUTOOPS_WEBSITE_RESPECT_ROBOTS_TXT` (default `true`)

## Known Limitations

- **Public Unauthenticated Pages Only:** Crawler does not authenticate, store website credentials, or submit forms.
- **No Headless Browser Runtime:** JavaScript-heavy client-only SPAs are detected (`spa_shell` category + explicit warning) and SSR/hydration metadata (`__NEXT_DATA__`, JSON-LD) is extracted, but client-side-only DOM execution is not performed because Playwright/Chromium is not installed in the backend runtime.
