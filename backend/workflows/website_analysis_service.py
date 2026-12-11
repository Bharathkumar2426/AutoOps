"""website_analysis_service.py - Project-Scoped Website Analysis, Crawling, and RAG Indexing Service.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.2)

Reuses existing Phase 7 RAG (Document, RecursiveCharacterChunker, resolve_embedding_model,
InMemoryVectorStore, RAGIndexingPipeline, RetrievalService, RAGPipeline) and Phase 9/11.3
RBAC, AuditRepository, and background ThreadPoolExecutor execution patterns.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import hashlib
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin
from sqlalchemy import select
from sqlalchemy.orm import Session

from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.documents.models import Document, DocumentMetadata
from rag.embeddings.factory import resolve_embedding_model
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.pipeline.pipeline import RAGPipeline
from rag.retrieval.models import RetrievalStrategy
from rag.retrieval.service import RetrievalService
from rag.vector_store.memory_store import InMemoryVectorStore

from ..config import BackendSettings
from ..db.base import utc_now
from ..db.engine import DatabaseManager
from ..db.exceptions import EntityNotFoundError, PersistenceValidationError
from ..db.models import ProjectWebsite, User, WebsiteAnalysisRun, WebsitePage
from ..db.repositories import AuditRepository
from ..db.services.auth_service import AuthorizationService
from ..security.rbac import Permission
from .website_discovery import (
    DiscoveredPageData,
    discover_html_page,
    is_path_allowed_by_robots,
    parse_robots_txt,
    parse_sitemap_xml,
)
from .website_security import (
    DNSResolver,
    SSRFBlockedError,
    URLValidationError,
    WebsiteFetchError,
    WebsiteTransport,
    is_same_site_scope,
    normalize_and_validate_url,
    resolve_and_validate_host,
    safe_http_fetch,
)

logger = logging.getLogger(__name__)


class DuplicateWebsiteAnalysisError(Exception):
    """Raised when an analysis is already queued or running for the same website."""


class WebsiteAnalysisExecutor:
    """In-process background executor for website crawling and RAG indexing."""

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="autoops-web")
        self._lock = threading.Lock()
        self._active_website_ids: Set[str] = set()
        self._futures: Dict[str, Future] = {}
        self._is_shutdown = False

    def submit_analysis(
        self,
        website_id: str,
        analysis_id: str,
        project_id: str,
        max_pages: int,
        max_depth: int,
        db_manager: DatabaseManager,
        settings: BackendSettings,
        transport: Optional[WebsiteTransport] = None,
        resolver: Optional[DNSResolver] = None,
    ) -> None:
        with self._lock:
            if self._is_shutdown:
                raise RuntimeError("WebsiteAnalysisExecutor is shutting down.")
            if website_id in self._active_website_ids:
                raise DuplicateWebsiteAnalysisError(
                    f"Website analysis is already active for website '{website_id}'."
                )
            self._active_website_ids.add(website_id)

        def _worker() -> None:
            try:
                with db_manager.session_scope() as session:
                    svc = WebsiteAnalysisService(
                        session=session,
                        settings=settings,
                        transport=transport,
                        resolver=resolver,
                    )
                    svc.execute_analysis_run(
                        analysis_id=analysis_id,
                        website_id=website_id,
                        project_id=project_id,
                        max_pages=max_pages,
                        max_depth=max_depth,
                    )
            except Exception as exc:
                logger.exception("Website analysis background job failed for '%s': %s", analysis_id, exc)
                try:
                    with db_manager.session_scope() as err_db:
                        run = err_db.get(WebsiteAnalysisRun, analysis_id)
                        site = err_db.get(ProjectWebsite, website_id)
                        if run is not None and run.status in ("queued", "running"):
                            run.status = "failed"
                            run.error_message = str(exc)[:1000]
                            run.completed_at = utc_now()
                        if site is not None and site.analysis_status in ("queued", "running"):
                            site.analysis_status = "failed"
                            site.last_error = str(exc)[:1000]
                except Exception:
                    pass
            finally:
                with self._lock:
                    self._active_website_ids.discard(website_id)
                    self._futures.pop(analysis_id, None)

        fut = self._pool.submit(_worker)
        with self._lock:
            self._futures[analysis_id] = fut

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._is_shutdown = True
        self._pool.shutdown(wait=wait)


class WebsiteAnalysisService:
    """Manages project-scoped website registration, SSRF-safe crawling, and RAG indexing."""

    def __init__(
        self,
        session: Session,
        settings: BackendSettings,
        transport: Optional[WebsiteTransport] = None,
        resolver: Optional[DNSResolver] = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.transport = transport
        self.resolver = resolver
        self.authz = AuthorizationService(session)
        self.audit_repo = AuditRepository(session)

    def register_website(self, user: User, project_id: str, raw_url: str) -> ProjectWebsite:
        self.authz.verify_project_access(user, project_id, Permission.WORKSPACE_MANAGE)
        norm = normalize_and_validate_url(raw_url)
        # Validate host/DNS at registration time to reject localhost/private/metadata targets early
        resolve_and_validate_host(norm.hostname, norm.port, resolver=self.resolver)

        existing = self.session.scalars(
            select(ProjectWebsite).where(
                ProjectWebsite.project_id == project_id,
                ProjectWebsite.normalized_url == norm.url,
            )
        ).first()
        if existing is not None:
            raise PersistenceValidationError(
                f"Website '{norm.url}' is already registered in this project."
            )

        site = ProjectWebsite(
            project_id=project_id,
            created_by_user_id=user.id,
            submitted_url=raw_url.strip()[:2048],
            normalized_url=norm.url,
            domain=norm.hostname,
            scheme=norm.scheme,
            analysis_status="pending",
            website_metadata={},
        )
        self.session.add(site)
        self.session.flush()

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="website.registered",
            project_id=project_id,
            resource_type="project_website",
            resource_id=site.id,
            event_details={"normalized_url": site.normalized_url, "domain": site.domain},
        )
        self.session.commit()
        return site

    def list_project_websites(self, user: User, project_id: str) -> List[ProjectWebsite]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        return list(
            self.session.scalars(
                select(ProjectWebsite)
                .where(ProjectWebsite.project_id == project_id)
                .order_by(ProjectWebsite.created_at.desc())
            ).all()
        )

    def get_project_website(self, user: User, project_id: str, website_id: str) -> ProjectWebsite:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        site = self.session.get(ProjectWebsite, website_id)
        if site is None or site.project_id != project_id:
            raise EntityNotFoundError(f"Website '{website_id}' not found in project '{project_id}'.")
        return site

    def delete_project_website(self, user: User, project_id: str, website_id: str) -> None:
        self.authz.verify_project_access(user, project_id, Permission.WORKSPACE_MANAGE)
        site = self.get_project_website(user, project_id, website_id)
        target_url = site.normalized_url

        # Safely remove only this website's RAG index directory if it exists
        idx_dir = self._get_index_path(project_id, site.id).parent
        if idx_dir.exists() and idx_dir.is_dir():
            shutil.rmtree(idx_dir, ignore_errors=True)

        self.session.delete(site)
        self.audit_repo.record_event(
            actor_reference=user.id,
            action="website.removed",
            project_id=project_id,
            resource_type="project_website",
            resource_id=website_id,
            event_details={"normalized_url": target_url},
        )
        self.session.commit()

    def list_analysis_runs(self, user: User, project_id: str, website_id: str) -> List[WebsiteAnalysisRun]:
        self.get_project_website(user, project_id, website_id)
        return list(
            self.session.scalars(
                select(WebsiteAnalysisRun)
                .where(
                    WebsiteAnalysisRun.project_id == project_id,
                    WebsiteAnalysisRun.website_id == website_id,
                )
                .order_by(WebsiteAnalysisRun.created_at.desc())
            ).all()
        )

    def get_analysis_run(
        self,
        user: User,
        project_id: str,
        website_id: str,
        analysis_id: str,
    ) -> WebsiteAnalysisRun:
        self.get_project_website(user, project_id, website_id)
        run = self.session.get(WebsiteAnalysisRun, analysis_id)
        if run is None or run.project_id != project_id or run.website_id != website_id:
            raise EntityNotFoundError(f"Website analysis '{analysis_id}' not found.")
        return run

    def list_discovered_pages(
        self,
        user: User,
        project_id: str,
        website_id: str,
        analysis_run_id: Optional[str] = None,
    ) -> List[WebsitePage]:
        site = self.get_project_website(user, project_id, website_id)
        target_run_id = analysis_run_id or site.last_analysis_id
        if not target_run_id:
            return []
        return list(
            self.session.scalars(
                select(WebsitePage)
                .where(
                    WebsitePage.project_id == project_id,
                    WebsitePage.website_id == website_id,
                    WebsitePage.analysis_run_id == target_run_id,
                )
                .order_by(WebsitePage.depth.asc(), WebsitePage.url.asc())
            ).all()
        )

    def start_analysis(
        self,
        user: User,
        project_id: str,
        website_id: str,
        executor: WebsiteAnalysisExecutor,
        db_manager: DatabaseManager,
        max_pages: Optional[int] = None,
        max_depth: Optional[int] = None,
    ) -> WebsiteAnalysisRun:
        self.authz.verify_project_access(user, project_id, Permission.WORKSPACE_MANAGE)
        site = self.get_project_website(user, project_id, website_id)

        active = self.session.scalars(
            select(WebsiteAnalysisRun).where(
                WebsiteAnalysisRun.website_id == site.id,
                WebsiteAnalysisRun.status.in_(["queued", "running"]),
            )
        ).first()
        if active is not None:
            raise DuplicateWebsiteAnalysisError(
                f"Website analysis '{active.id}' is already {active.status}."
            )

        eff_pages = min(
            max_pages or self.settings.website_max_pages_per_analysis,
            self.settings.website_max_pages_per_analysis,
        )
        eff_depth = min(
            max_depth if max_depth is not None else self.settings.website_max_crawl_depth,
            self.settings.website_max_crawl_depth,
        )

        run = WebsiteAnalysisRun(
            website_id=site.id,
            project_id=project_id,
            triggered_by_user_id=user.id,
            status="queued",
            max_pages=eff_pages,
            max_depth=eff_depth,
            rag_index_ref=f"website:{project_id}:{site.id}",
        )
        self.session.add(run)
        self.session.flush()

        site.analysis_status = "queued"
        site.last_analysis_id = run.id
        site.last_error = None

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="website.analysis_queued",
            project_id=project_id,
            resource_type="website_analysis_run",
            resource_id=run.id,
            event_details={"website_id": site.id, "url": site.normalized_url},
        )
        self.session.commit()

        executor.submit_analysis(
            website_id=site.id,
            analysis_id=run.id,
            project_id=project_id,
            max_pages=eff_pages,
            max_depth=eff_depth,
            db_manager=db_manager,
            settings=self.settings,
            transport=self.transport,
            resolver=self.resolver,
        )
        return run

    def _get_index_path(self, project_id: str, website_id: str) -> Path:
        root = Path(self.settings.rag_index_root).resolve()
        target = (root / project_id / "websites" / website_id / "index.json").resolve()
        if os.path.commonpath([str(target), str(root)]) != str(root):
            raise PersistenceValidationError("Invalid website RAG index path.")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def execute_analysis_run(
        self,
        analysis_id: str,
        website_id: str,
        project_id: str,
        max_pages: int,
        max_depth: int,
    ) -> WebsiteAnalysisRun:
        run = self.session.get(WebsiteAnalysisRun, analysis_id)
        site = self.session.get(ProjectWebsite, website_id)
        if run is None or site is None:
            raise EntityNotFoundError("Website analysis run or website not found.")

        run.status = "running"
        run.started_at = utc_now()
        site.analysis_status = "running"
        self.session.commit()

        warnings: List[str] = []
        disallowed_paths: List[str] = []
        sitemap_urls: List[str] = []
        robots_status = "not_checked"

        try:
            root_norm = normalize_and_validate_url(site.normalized_url)
            base_origin = f"{root_norm.scheme}://{root_norm.hostname}"

            # 1. Fetch robots.txt (optional)
            if self.settings.website_respect_robots_txt:
                robots_url = f"{base_origin}/robots.txt"
                try:
                    r_resp = safe_http_fetch(
                        robots_url,
                        timeout_seconds=self.settings.website_request_timeout_seconds,
                        max_bytes=min(256 * 1024, self.settings.website_max_response_bytes),
                        max_redirects=self.settings.website_max_redirects,
                        max_retries=0,
                        transport=self.transport,
                        resolver=self.resolver,
                    )
                    if r_resp.status_code == 200:
                        robots_status = "found"
                        disallowed_paths, sitemap_urls = parse_robots_txt(
                            r_resp.body.decode("utf-8", errors="replace")
                        )
                    else:
                        robots_status = f"http_{r_resp.status_code}"
                except Exception as exc:
                    robots_status = "unavailable"
                    warnings.append(f"robots.txt unavailable: {exc}")

            # 2. Fetch sitemap.xml if advertised or at default location
            candidate_sitemaps = sitemap_urls[:2] if sitemap_urls else [f"{base_origin}/sitemap.xml"]
            discovered_sitemap_urls: List[str] = []
            sitemap_status = "not_found"
            for sm_url in candidate_sitemaps:
                try:
                    sm_norm = normalize_and_validate_url(sm_url)
                    if not is_same_site_scope(
                        sm_norm.hostname,
                        site.domain,
                        allow_subdomains=self.settings.website_allow_subdomains,
                    ):
                        continue
                    sm_resp = safe_http_fetch(
                        sm_norm.url,
                        timeout_seconds=self.settings.website_request_timeout_seconds,
                        max_bytes=self.settings.website_max_response_bytes,
                        max_redirects=self.settings.website_max_redirects,
                        max_retries=0,
                        transport=self.transport,
                        resolver=self.resolver,
                    )
                    if sm_resp.status_code == 200:
                        extracted = parse_sitemap_xml(sm_resp.body, limit=max_pages)
                        if extracted:
                            sitemap_status = "found"
                            discovered_sitemap_urls.extend(extracted)
                            break
                except Exception:
                    pass

            # 3. Controlled BFS crawl with concurrency, domain throttling, and SSRF checks
            queue: deque[Tuple[str, int]] = deque([(site.normalized_url, 0)])
            queued_urls: Set[str] = {site.normalized_url}
            for sm_u in discovered_sitemap_urls:
                try:
                    sm_n = normalize_and_validate_url(sm_u)
                    if (
                        sm_n.url not in queued_urls
                        and is_same_site_scope(sm_n.hostname, site.domain, self.settings.website_allow_subdomains)
                        and len(queued_urls) < max_pages * 2
                    ):
                        queued_urls.add(sm_n.url)
                        queue.append((sm_n.url, 1))
                except Exception:
                    continue

            visited: Set[str] = set()
            discovered_pages: List[Tuple[int, DiscoveredPageData]] = []
            pages_failed = 0
            total_bytes = 0
            domain_lock = threading.Lock()
            last_req_ts = 0.0

            def _fetch_one(target_url: str, depth: int) -> Tuple[str, int, Optional[DiscoveredPageData], int, Optional[str]]:
                nonlocal last_req_ts
                if self.settings.website_domain_delay_seconds > 0:
                    with domain_lock:
                        now = time.monotonic()
                        wait = self.settings.website_domain_delay_seconds - (now - last_req_ts)
                        if wait > 0:
                            time.sleep(wait)
                        last_req_ts = time.monotonic()

                if self.settings.website_respect_robots_txt and not is_path_allowed_by_robots(target_url, disallowed_paths):
                    return target_url, depth, None, 0, f"Skipped '{target_url}' due to robots.txt Disallow rule."

                resp = safe_http_fetch(
                    target_url,
                    timeout_seconds=self.settings.website_request_timeout_seconds,
                    max_bytes=self.settings.website_max_response_bytes,
                    max_redirects=self.settings.website_max_redirects,
                    max_retries=self.settings.website_max_retries,
                    transport=self.transport,
                    resolver=self.resolver,
                )
                ct = (resp.headers.get("content-type") or "").lower()
                if resp.status_code >= 400:
                    return target_url, depth, None, len(resp.body), f"URL '{target_url}' returned HTTP {resp.status_code}."
                if ct and not any(t in ct for t in ("text/html", "application/xhtml+xml", "text/plain")):
                    return target_url, depth, None, len(resp.body), f"Skipped unsupported content-type '{ct}' at '{target_url}'."

                page_data = discover_html_page(
                    url=resp.final_url,
                    status_code=resp.status_code,
                    headers=resp.headers,
                    raw_body=resp.body,
                    root_domain=site.domain,
                    allow_subdomains=self.settings.website_allow_subdomains,
                )
                return target_url, depth, page_data, len(resp.body), None

            with ThreadPoolExecutor(max_workers=self.settings.website_max_concurrent_requests) as crawl_pool:
                while queue and len(discovered_pages) + pages_failed < max_pages:
                    batch: List[Tuple[str, int]] = []
                    remaining_budget = max_pages - (len(discovered_pages) + pages_failed)
                    while queue and len(batch) < min(self.settings.website_max_concurrent_requests, remaining_budget):
                        cand_url, cand_depth = queue.popleft()
                        if cand_url in visited:
                            continue
                        visited.add(cand_url)
                        batch.append((cand_url, cand_depth))

                    if not batch:
                        break

                    futures = {crawl_pool.submit(_fetch_one, u, d): (u, d) for u, d in batch}
                    for fut in as_completed(futures):
                        u, d = futures[fut]
                        try:
                            _, depth, pdata, byte_len, warn = fut.result()
                            total_bytes += byte_len
                            if warn:
                                warnings.append(warn)
                                pages_failed += 1
                                continue
                            if pdata is not None:
                                discovered_pages.append((depth, pdata))
                                warnings.extend(pdata.warnings)
                                if depth < max_depth:
                                    for link in pdata.internal_links:
                                        if link not in visited and link not in queued_urls and len(queued_urls) < max_pages * 3:
                                            queued_urls.add(link)
                                            queue.append((link, depth + 1))
                        except (SSRFBlockedError, URLValidationError, WebsiteFetchError) as exc:
                            pages_failed += 1
                            warnings.append(f"Failed '{u}': {exc}")
                        except Exception as exc:
                            pages_failed += 1
                            warnings.append(f"Unexpected error on '{u}': {exc}")

            if not discovered_pages:
                raise WebsiteFetchError(
                    f"No accessible HTML pages could be discovered for '{site.normalized_url}'."
                )

            # 4. Persist WebsitePage rows & RAG chunks with strict embedding compatibility
            index_path = self._get_index_path(project_id, site.id)
            embed_model = resolve_embedding_model(
                index_path=str(index_path) if index_path.exists() else None,
            )
            if index_path.exists():
                header = InMemoryVectorStore.inspect_index_file(str(index_path))
                if header is not None:
                    saved_dim = header.get("dimension")
                    saved_model = header.get("embedding_model")
                    if saved_dim is not None and saved_dim != embed_model.dimension:
                        raise PersistenceValidationError(
                            f"Existing website index uses dimension {saved_dim} (model '{saved_model}'), "
                            f"incompatible with configured dimension {embed_model.dimension} (model '{embed_model.model_name}')."
                        )
                    if saved_model and saved_model != embed_model.model_name:
                        raise PersistenceValidationError(
                            f"Existing website index uses model '{saved_model}', "
                            f"incompatible with configured model '{embed_model.model_name}'."
                        )

            vector_store = InMemoryVectorStore(
                dimension=embed_model.dimension,
                on_duplicate="overwrite",
                persist_path=None,
            )
            vector_store.embedding_model_name = embed_model.model_name
            vector_store.is_semantic = embed_model.is_semantic
            vector_store.persist_path = str(index_path)

            indexing_pipeline = RAGIndexingPipeline(
                chunker=RecursiveCharacterChunker(chunk_size=1200, chunk_overlap=150),
                embedding_model=embed_model,
                vector_store=vector_store,
            )

            docs_to_index: List[Document] = []
            page_records: List[WebsitePage] = []
            category_counts: Dict[str, int] = {}
            tech_map: Dict[str, Dict[str, str]] = {}
            hierarchy: List[Dict[str, Any]] = []
            total_forms = 0

            for depth, pdata in discovered_pages:
                category_counts[pdata.page_category] = category_counts.get(pdata.page_category, 0) + 1
                total_forms += len(pdata.forms)
                for t in pdata.technology_indicators:
                    tech_map[t["name"]] = t
                hierarchy.append({
                    "url": pdata.url,
                    "title": pdata.title,
                    "depth": depth,
                    "category": pdata.page_category,
                    "internal_links_count": len(pdata.internal_links),
                })

                c_hash = hashlib.sha256(pdata.sanitized_text.encode("utf-8")).hexdigest()
                doc_id = f"web:{site.id}:{pdata.url}"
                if pdata.sanitized_text.strip():
                    docs_to_index.append(
                        Document(
                            document_id=doc_id,
                            source_name=pdata.title or pdata.url,
                            source_path=pdata.url,
                            file_type="html",
                            extracted_text=(
                                f"Website: {site.normalized_url}\n"
                                f"Page URL: {pdata.url}\n"
                                f"Title: {pdata.title or ''}\n"
                                f"Category: {pdata.page_category}\n\n"
                                f"{pdata.sanitized_text}"
                            ),
                            metadata=DocumentMetadata(
                                source_name=pdata.title or pdata.url,
                                source_path=pdata.url,
                                file_type="html",
                                file_extension=".html",
                                file_size_bytes=len(pdata.sanitized_text.encode("utf-8")),
                                custom={
                                    "project_id": project_id,
                                    "website_id": site.id,
                                    "website_url": site.normalized_url,
                                    "page_url": pdata.url,
                                    "page_title": pdata.title,
                                    "page_category": pdata.page_category,
                                    "source_type": "website",
                                },
                            ),
                        )
                    )

                page_records.append(
                    WebsitePage(
                        website_id=site.id,
                        analysis_run_id=run.id,
                        project_id=project_id,
                        url=pdata.url,
                        canonical_url=pdata.canonical_url,
                        status_code=pdata.status_code,
                        content_type=pdata.content_type,
                        depth=depth,
                        title=pdata.title,
                        meta_description=pdata.meta_description,
                        page_category=pdata.page_category,
                        category_evidence=pdata.category_evidence,
                        headings=pdata.headings,
                        internal_links=pdata.internal_links,
                        external_links=pdata.external_links,
                        navigation_items=pdata.navigation_items,
                        images=pdata.images,
                        forms=pdata.forms,
                        technology_indicators=pdata.technology_indicators,
                        sanitized_text_excerpt=pdata.sanitized_excerpt,
                        content_hash=c_hash,
                        chunk_count=1 if pdata.sanitized_text.strip() else 0,
                    )
                )

            total_chunks = 0
            if docs_to_index:
                summary = indexing_pipeline.index_documents(docs_to_index)
                total_chunks = summary.total_chunks
                vector_store.persist(str(index_path))

            for page_row in page_records:
                self.session.add(page_row)

            root_page = next((p for _, p in discovered_pages if p.url == site.normalized_url), discovered_pages[0][1])
            structured_summary = {
                "website_identity": {
                    "url": site.normalized_url,
                    "domain": site.domain,
                    "title": root_page.title,
                    "description": root_page.meta_description,
                    "canonical_url": root_page.canonical_url,
                },
                "page_categories": category_counts,
                "page_hierarchy": hierarchy,
                "technology_indicators": list(tech_map.values()),
                "forms_detected": total_forms,
                "robots_txt": {"status": robots_status, "disallowed_count": len(disallowed_paths)},
                "sitemap": {"status": sitemap_status, "urls_discovered": len(discovered_sitemap_urls)},
                "crawl_stats": {
                    "pages_discovered": len(discovered_pages),
                    "pages_failed": pages_failed,
                    "total_bytes_fetched": total_bytes,
                    "max_pages": max_pages,
                    "max_depth": max_depth,
                },
            }

            run.status = "completed"
            run.pages_discovered = len(discovered_pages)
            run.pages_failed = pages_failed
            run.total_bytes_fetched = total_bytes
            run.indexed_chunks_count = total_chunks
            run.structured_summary = structured_summary
            run.warnings = list(dict.fromkeys(warnings))[:50]
            run.completed_at = utc_now()

            site.title = root_page.title
            site.description = root_page.meta_description
            site.canonical_url = root_page.canonical_url
            site.analysis_status = "completed"
            site.last_analyzed_at = run.completed_at
            site.discovered_pages_count = len(discovered_pages)
            site.indexed_chunks_count = total_chunks
            site.last_error = None
            site.website_metadata = {
                "technologies": list(tech_map.values()),
                "page_categories": category_counts,
                "robots_status": robots_status,
                "sitemap_status": sitemap_status,
            }

            self.audit_repo.record_event(
                actor_reference=run.triggered_by_user_id or "system",
                action="website.analysis_completed",
                project_id=project_id,
                resource_type="website_analysis_run",
                resource_id=run.id,
                event_details={
                    "website_id": site.id,
                    "pages_discovered": len(discovered_pages),
                    "indexed_chunks_count": total_chunks,
                },
            )
            self.session.commit()
            return run

        except Exception as exc:
            run.status = "failed"
            run.error_message = str(exc)[:1000]
            run.warnings = list(dict.fromkeys(warnings))[:50]
            run.completed_at = utc_now()
            site.analysis_status = "failed"
            site.last_error = str(exc)[:1000]
            self.audit_repo.record_event(
                actor_reference=run.triggered_by_user_id or "system",
                action="website.analysis_failed",
                project_id=project_id,
                resource_type="website_analysis_run",
                resource_id=run.id,
                event_details={"website_id": site.id, "error": str(exc)[:300]},
            )
            self.session.commit()
            raise

    def retrieve_project_website_context(
        self,
        project_id: str,
        query: str,
        top_k: int = 5,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Retrieves grounded evidence chunks from project-scoped website RAG indexes."""
        sites = list(
            self.session.scalars(
                select(ProjectWebsite).where(
                    ProjectWebsite.project_id == project_id,
                    ProjectWebsite.analysis_status == "completed",
                )
            ).all()
        )
        if not sites:
            return [], None

        combined_items: List[Dict[str, Any]] = []
        summaries: List[str] = []

        for site in sites:
            idx_path = Path(self.settings.rag_index_root).resolve() / project_id / "websites" / site.id / "index.json"
            if not idx_path.exists():
                continue

            embed_model = resolve_embedding_model(index_path=str(idx_path))
            header = InMemoryVectorStore.inspect_index_file(str(idx_path))
            if header is not None:
                saved_dim = header.get("dimension")
                saved_model = header.get("embedding_model")
                if saved_dim is not None and saved_dim != embed_model.dimension:
                    raise PersistenceValidationError(
                        f"Persisted website index for '{site.normalized_url}' uses dimension {saved_dim} "
                        f"but configured embedding dimension is {embed_model.dimension}."
                    )
                if saved_model and saved_model != embed_model.model_name:
                    raise PersistenceValidationError(
                        f"Persisted website index for '{site.normalized_url}' uses model '{saved_model}' "
                        f"but configured model is '{embed_model.model_name}'."
                    )

            store = InMemoryVectorStore(dimension=embed_model.dimension, on_duplicate="overwrite")
            store.load(str(idx_path))
            if store.count() == 0:
                continue

            retrieval_svc = RetrievalService(vector_store=store, embedding_model=embed_model)
            rag_pipeline = RAGPipeline(
                retrieval_service=retrieval_svc,
                default_provider=self.settings.default_llm_provider,
            )
            rag_resp = rag_pipeline.query(query=query, strategy=RetrievalStrategy.HYBRID, top_k=top_k)
            if rag_resp.answer:
                summaries.append(f"[Website {site.domain}] {rag_resp.answer}")

            for chunk in rag_resp.evidence:
                meta = getattr(chunk, "metadata", {}) or {}
                page_url = meta.get("page_url") or getattr(chunk, "source_path", None) or site.normalized_url
                combined_items.append({
                    "source_file": page_url,
                    "source_type": "website",
                    "website_url": site.normalized_url,
                    "page_url": page_url,
                    "page_category": meta.get("page_category"),
                    "chunk_id": chunk.chunk_id,
                    "score": getattr(chunk, "score", 0.0),
                    "excerpt": (chunk.text or "")[:500],
                })

        combined_items.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
        return combined_items[:top_k], ("\n".join(summaries) if summaries else None)
