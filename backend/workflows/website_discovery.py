"""website_discovery.py - Structured HTML/SPA/Sitemap/Robots Discovery & Extraction.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.2)

Pure-stdlib HTMLParser & XML parser with:
- Structured extraction of metadata, headings, nav, links, images, forms (never submitted), JSON-LD, __NEXT_DATA__.
- Page category classification backed by explicit evidence.
- Public technology indicator detection backed by explicit evidence.
- robots.txt and sitemap.xml parsing.
- Prompt-injection & malicious HTML sanitization via Phase 11.3 sanitize_untrusted_text.
"""

from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

from agents.safety.prompt_guard import sanitize_untrusted_text
from .website_security import is_same_site_scope, normalize_and_validate_url


@dataclass
class DiscoveredPageData:
    url: str
    canonical_url: Optional[str]
    status_code: int
    content_type: str
    title: Optional[str]
    meta_description: Optional[str]
    page_category: str
    category_evidence: List[str]
    headings: List[Dict[str, str]]
    internal_links: List[str]
    external_links: List[str]
    navigation_items: List[Dict[str, str]]
    images: List[Dict[str, str]]
    forms: List[Dict[str, Any]]
    technology_indicators: List[Dict[str, str]]
    sanitized_text: str
    sanitized_excerpt: str
    is_spa_shell: bool = False
    warnings: List[str] = field(default_factory=list)


class _StructuredHTMLParser(HTMLParser):
    """Lightweight HTML parser extracting structure, links, forms, and visible text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: Optional[str] = None
        self.meta_description: Optional[str] = None
        self.meta_generator: Optional[str] = None
        self.canonical_url: Optional[str] = None
        self.headings: List[Dict[str, str]] = []
        self.links: List[Tuple[str, str, bool]] = []  # (href, text, in_nav)
        self.images: List[Dict[str, str]] = []
        self.forms: List[Dict[str, Any]] = []
        self.script_srcs: List[str] = []
        self.json_ld_blocks: List[str] = []
        self.next_data_json: Optional[str] = None
        self.text_parts: List[str] = []
        self.has_root_mount = False

        self._in_title = False
        self._title_buf: List[str] = []
        self._in_heading: Optional[str] = None
        self._heading_buf: List[str] = []
        self._in_anchor = False
        self._anchor_href: Optional[str] = None
        self._anchor_buf: List[str] = []
        self._nav_depth = 0
        self._skip_depth = 0
        self._in_json_ld = False
        self._in_next_data = False
        self._script_buf: List[str] = []
        self._current_form: Optional[Dict[str, Any]] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
            if t == "script":
                src = attr_map.get("src", "").strip()
                if src:
                    self.script_srcs.append(src)
                if attr_map.get("type", "").lower() == "application/ld+json":
                    self._in_json_ld = True
                    self._script_buf = []
                elif attr_map.get("id") == "__NEXT_DATA__":
                    self._in_next_data = True
                    self._script_buf = []
            return

        if t == "div" and attr_map.get("id") in ("root", "app", "__next", "__nuxt"):
            self.has_root_mount = True

        if t == "title":
            self._in_title = True
            self._title_buf = []
        elif t == "meta":
            name = attr_map.get("name", "").lower()
            prop = attr_map.get("property", "").lower()
            content = attr_map.get("content", "").strip()
            if (name == "description" or prop == "og:description") and content and not self.meta_description:
                self.meta_description = content[:1000]
            elif name == "generator" and content:
                self.meta_generator = content[:200]
        elif t == "link":
            rel = attr_map.get("rel", "").lower()
            href = attr_map.get("href", "").strip()
            if "canonical" in rel and href and not self.canonical_url:
                self.canonical_url = href
        elif t in ("h1", "h2", "h3", "h4"):
            self._in_heading = t
            self._heading_buf = []
        elif t == "nav":
            self._nav_depth += 1
        elif t == "a":
            href = attr_map.get("href", "").strip()
            if href:
                self._in_anchor = True
                self._anchor_href = href
                self._anchor_buf = []
        elif t == "img":
            src = attr_map.get("src", "").strip()
            alt = attr_map.get("alt", "").strip()
            if src and len(self.images) < 50:
                self.images.append({"src": src[:500], "alt": alt[:200]})
        elif t == "form":
            self._current_form = {
                "action": attr_map.get("action", "")[:300],
                "method": (attr_map.get("method") or "GET").upper()[:16],
                "fields": [],
            }
        elif t in ("input", "select", "textarea") and self._current_form is not None:
            ftype = (attr_map.get("type") or ("textarea" if t == "textarea" else "select" if t == "select" else "text")).lower()
            fname = attr_map.get("name") or attr_map.get("id") or ""
            if len(self._current_form["fields"]) < 30:
                self._current_form["fields"].append({"name": fname[:120], "type": ftype[:32]})

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            if self._in_json_ld and t == "script":
                self.json_ld_blocks.append("".join(self._script_buf).strip())
                self._in_json_ld = False
            elif self._in_next_data and t == "script":
                self.next_data_json = "".join(self._script_buf).strip()
                self._in_next_data = False
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if t == "title" and self._in_title:
            self._in_title = False
            title_text = re.sub(r"\s+", " ", "".join(self._title_buf)).strip()
            if title_text:
                self.title = title_text[:500]
        elif t == self._in_heading:
            text = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if text and len(self.headings) < 40:
                self.headings.append({"level": t, "text": text[:250]})
            self._in_heading = None
        elif t == "nav":
            self._nav_depth = max(0, self._nav_depth - 1)
        elif t == "a" and self._in_anchor:
            self._in_anchor = False
            label = re.sub(r"\s+", " ", "".join(self._anchor_buf)).strip()
            if self._anchor_href:
                self.links.append((self._anchor_href, label[:120], self._nav_depth > 0))
            self._anchor_href = None
        elif t == "form" and self._current_form is not None:
            if len(self.forms) < 20:
                self.forms.append(self._current_form)
            self._current_form = None

    def handle_data(self, data: str) -> None:
        if self._in_json_ld or self._in_next_data:
            self._script_buf.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_buf.append(data)
        if self._in_heading:
            self._heading_buf.append(data)
        if self._in_anchor:
            self._anchor_buf.append(data)
        cleaned = re.sub(r"\s+", " ", data).strip()
        if cleaned:
            self.text_parts.append(cleaned)


def parse_robots_txt(content: str) -> Tuple[List[str], List[str]]:
    """Parses Disallow paths for '*' / 'AutoOps-DiscoveryBot' and Sitemap URLs."""
    disallowed: List[str] = []
    sitemaps: List[str] = []
    active_agent = False

    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = [p.strip() for p in line.split(":", 1)]
        key_l = key.lower()
        if key_l == "user-agent":
            ua = val.lower()
            active_agent = ua == "*" or "autoops" in ua
        elif key_l == "disallow" and active_agent and val:
            disallowed.append(val)
        elif key_l == "sitemap" and val:
            sitemaps.append(val)
    return disallowed, sitemaps


def is_path_allowed_by_robots(url: str, disallowed_paths: List[str]) -> bool:
    if not disallowed_paths:
        return True
    path = urlparse(url).path or "/"
    for rule in disallowed_paths:
        if rule == "/":
            return False
        if rule and path.startswith(rule):
            return False
    return True


def parse_sitemap_xml(xml_bytes: bytes, limit: int = 50) -> List[str]:
    """Extracts <loc> URLs from sitemap.xml safely."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []
    urls: List[str] = []
    for elem in root.iter():
        if elem.tag.lower().endswith("loc") and elem.text:
            loc = elem.text.strip()
            if loc and loc not in urls:
                urls.append(loc)
                if len(urls) >= limit:
                    break
    return urls


def _detect_technologies(
    headers: Dict[str, str],
    html_text: str,
    parser: _StructuredHTMLParser,
) -> List[Dict[str, str]]:
    """Detects publicly exposed technology indicators strictly from observed evidence."""
    indicators: List[Dict[str, str]] = []
    seen: Set[str] = set()

    def _add(name: str, evidence: str, confidence: str) -> None:
        if name not in seen:
            seen.add(name)
            indicators.append({"name": name, "evidence": evidence, "confidence": confidence})

    server = headers.get("server")
    if server:
        _add("Server", f"HTTP header Server: {server[:80]}", "high")
    powered_by = headers.get("x-powered-by")
    if powered_by:
        _add("X-Powered-By", f"HTTP header X-Powered-By: {powered_by[:80]}", "high")

    if parser.meta_generator:
        _add("Generator", f"meta[name=generator]: {parser.meta_generator}", "high")
    if parser.next_data_json is not None or "/_next/" in html_text:
        _add("Next.js", "Found __NEXT_DATA__ or /_next/ asset path", "high")
    if "/_nuxt/" in html_text or "__NUXT__" in html_text:
        _add("Nuxt", "Found __NUXT__ or /_nuxt/ asset path", "high")
    if any("vite" in s.lower() for s in parser.script_srcs):
        _add("Vite", "Script source references Vite module bundle", "medium")
    if 'id="root"' in html_text or "react" in " ".join(parser.script_srcs).lower():
        _add("React / SPA Mount", "Found #root container or react script reference", "medium")
    if "wp-content" in html_text or "wp-includes" in html_text:
        _add("WordPress", "HTML references wp-content/wp-includes", "high")
    if parser.json_ld_blocks:
        _add("JSON-LD Structured Data", f"Found {len(parser.json_ld_blocks)} application/ld+json block(s)", "high")

    return indicators


def _classify_page(
    url: str,
    title: Optional[str],
    headings: List[Dict[str, str]],
    forms: List[Dict[str, Any]],
    text_len: int,
    is_spa_shell: bool,
) -> Tuple[str, List[str]]:
    """Classifies page category using observable URL, heading, form, and content evidence."""
    path = (urlparse(url).path or "/").lower()
    combined = f"{path} {(title or '').lower()} {' '.join(h['text'].lower() for h in headings[:5])}"

    if any(f for f in forms if any(fld.get("type") == "password" for fld in f.get("fields", []))) or any(
        kw in path for kw in ("/login", "/signin", "/sign-in", "/signup", "/register", "/auth")
    ):
        return "authentication", ["URL path or password form input indicates authentication flow"]

    if any(kw in path for kw in ("/docs", "/documentation", "/guide", "/manual")) or "documentation" in combined:
        return "documentation", ["URL path or title/headings indicate documentation"]

    if any(kw in path for kw in ("/api", "/swagger", "/openapi", "/graphql")) or "api reference" in combined:
        return "api_reference", ["URL path or headings indicate API reference"]

    if any(kw in path for kw in ("/contact", "/support", "/help")) or "contact us" in combined:
        return "contact", ["URL path or headings indicate contact/support"]

    if any(kw in path for kw in ("/pricing", "/plans")):
        return "pricing", ["URL path indicates pricing/plans"]

    if any(kw in path for kw in ("/dashboard", "/console", "/admin", "/app")):
        return "dashboard", ["URL path indicates application dashboard/console"]

    if is_spa_shell and text_len < 120:
        return "spa_shell", ["Minimal server-rendered text with SPA mount/script markers"]

    if path in ("/", "/index.html", ""):
        return "landing", ["Root path of the registered website"]

    return "general", ["Public content page without specialized category signals"]


def discover_html_page(
    url: str,
    status_code: int,
    headers: Dict[str, str],
    raw_body: bytes,
    root_domain: str,
    allow_subdomains: bool = True,
) -> DiscoveredPageData:
    """Parses an HTTP response into structured, sanitized discovery metadata."""
    content_type = (headers.get("content-type") or "text/html").split(";")[0].strip().lower()
    html_text = raw_body.decode("utf-8", errors="replace")

    parser = _StructuredHTMLParser()
    parser.feed(html_text)
    parser.close()

    internal_links: List[str] = []
    external_links: List[str] = []
    nav_items: List[Dict[str, str]] = []
    seen_int: Set[str] = set()
    seen_ext: Set[str] = set()

    for raw_href, label, in_nav in parser.links:
        if raw_href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
            continue
        joined = urljoin(url, raw_href)
        try:
            norm = normalize_and_validate_url(joined)
        except Exception:
            continue

        if is_same_site_scope(norm.hostname, root_domain, allow_subdomains=allow_subdomains):
            if norm.url not in seen_int and len(internal_links) < 100:
                seen_int.add(norm.url)
                internal_links.append(norm.url)
            if in_nav and len(nav_items) < 40:
                nav_items.append({"label": label or norm.path, "url": norm.url})
        else:
            if norm.url not in seen_ext and len(external_links) < 50:
                seen_ext.add(norm.url)
                external_links.append(norm.url)

    # Include structured hydration text if present (useful for Next.js / JSON-LD SPAs)
    extra_parts: List[str] = []
    if parser.json_ld_blocks:
        for block in parser.json_ld_blocks[:3]:
            try:
                parsed_ld = json.loads(block)
                extra_parts.append(f"JSON-LD: {json.dumps(parsed_ld)[:800]}")
            except json.JSONDecodeError:
                pass
    if parser.next_data_json:
        try:
            nd = json.loads(parser.next_data_json)
            props = nd.get("props", {}).get("pageProps")
            if props:
                extra_parts.append(f"Hydrated PageProps: {json.dumps(props)[:800]}")
        except json.JSONDecodeError:
            pass

    visible_text = " ".join(parser.text_parts)
    is_spa_shell = parser.has_root_mount and len(visible_text) < 150
    combined_raw = "\n".join(p for p in [visible_text, *extra_parts] if p).strip()

    # Sanitize untrusted website text against prompt injection and secret leaks
    sanitized_scan = sanitize_untrusted_text(combined_raw, neutralize_delimiters=True)
    sanitized_text = sanitized_scan.sanitized_text
    sanitized_excerpt = sanitized_text[:1500]

    techs = _detect_technologies(headers, html_text, parser)
    category, cat_evidence = _classify_page(
        url=url,
        title=parser.title,
        headings=parser.headings,
        forms=parser.forms,
        text_len=len(visible_text),
        is_spa_shell=is_spa_shell,
    )

    warnings: List[str] = []
    if is_spa_shell:
        warnings.append(
            f"Page '{url}' appears to be a JavaScript-rendered SPA shell; dynamic client-only content "
            "may not be visible without a headless browser runtime."
        )

    canonical = None
    if parser.canonical_url:
        try:
            canonical = normalize_and_validate_url(urljoin(url, parser.canonical_url)).url
        except Exception:
            canonical = None

    return DiscoveredPageData(
        url=url,
        canonical_url=canonical,
        status_code=status_code,
        content_type=content_type,
        title=sanitize_untrusted_text(parser.title, neutralize_delimiters=True).sanitized_text if parser.title else None,
        meta_description=(
            sanitize_untrusted_text(parser.meta_description, neutralize_delimiters=True).sanitized_text
            if parser.meta_description
            else None
        ),
        page_category=category,
        category_evidence=cat_evidence,
        headings=parser.headings,
        internal_links=internal_links,
        external_links=external_links,
        navigation_items=nav_items,
        images=parser.images,
        forms=parser.forms,
        technology_indicators=techs,
        sanitized_text=sanitized_text,
        sanitized_excerpt=sanitized_excerpt,
        is_spa_shell=is_spa_shell,
        warnings=warnings,
    )
