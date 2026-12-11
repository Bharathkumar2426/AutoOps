"""website_security.py - SSRF-Safe URL Validation, DNS Pinning & Bounded HTTP Fetcher.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.2)

Security guarantees:
- Enforces HTTP/HTTPS schemes only; rejects embedded credentials, control chars, unsafe ports.
- Blocks localhost, loopback, private, link-local, multicast, reserved, unspecified, and cloud metadata IPs.
- Resolves DNS before connecting and pins the TCP connection to the validated IP (preventing DNS rebinding).
- Re-validates every redirect hop against the same SSRF rules.
- Strips sensitive headers (never forwards AutoOps Authorization/Cookie headers).
- Enforces strict timeout and streaming max_response_bytes limits.
"""

from dataclasses import dataclass
import http.client
import ipaddress
import socket
import ssl
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse, urlunparse


class URLValidationError(ValueError):
    """Raised when a submitted or discovered URL is malformed or unsupported."""


class SSRFBlockedError(PermissionError):
    """Raised when a URL resolves to or targets a blocked/private/metadata network address."""


class WebsiteFetchError(RuntimeError):
    """Raised when fetching a public URL fails due to timeout, size limit, redirects, or network error."""

    def __init__(self, message: str, retryable: bool = False, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True)
class NormalizedURL:
    url: str
    scheme: str
    hostname: str
    port: int
    path: str


@dataclass(frozen=True)
class FetchResponse:
    final_url: str
    status_code: int
    headers: Dict[str, str]
    body: bytes
    redirect_chain: List[str]


# (url, timeout_seconds, max_bytes, headers) -> (status_code, response_headers_dict, body_bytes)
WebsiteTransport = Callable[[str, float, int, Dict[str, str]], Tuple[int, Dict[str, str], bytes]]
# (hostname, port) -> List[ip_str]
DNSResolver = Callable[[str, int], List[str]]

ALLOWED_PORTS = {80, 443}
BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "host.docker.internal",
    "gateway.docker.internal",
}
BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".arpa")

_CLOUD_METADATA_NETS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)


def normalize_and_validate_url(raw_url: str) -> NormalizedURL:
    """Validates and normalizes a public HTTP/HTTPS URL."""
    if not isinstance(raw_url, str):
        raise URLValidationError("URL must be a string.")
    cleaned = raw_url.strip()
    if not cleaned or len(cleaned) > 2048:
        raise URLValidationError("URL must be between 1 and 2048 characters.")
    if any(ord(ch) < 32 or ch in ("\r", "\n", "\t") for ch in cleaned):
        raise URLValidationError("URL contains invalid control characters.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise URLValidationError("Only http:// and https:// URLs are supported.")

    if parsed.username or parsed.password:
        raise URLValidationError("Embedded credentials in URLs are not permitted.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname or any(ch.isspace() for ch in hostname):
        raise URLValidationError("URL must include a valid hostname.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise URLValidationError("URL contains an invalid port.") from exc

    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    if effective_port not in ALLOWED_PORTS:
        raise URLValidationError(
            f"Port {effective_port} is not permitted. Only standard HTTP (80) and HTTPS (443) ports are allowed."
        )

    netloc = hostname if port is None or port in ALLOWED_PORTS and (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ) else f"{hostname}:{effective_port}"

    path = parsed.path or "/"
    normalized = urlunparse((scheme, netloc, path, "", parsed.query, ""))
    return NormalizedURL(
        url=normalized,
        scheme=scheme,
        hostname=hostname,
        port=effective_port,
        path=path,
    )


def validate_ip_address(ip_str: str) -> None:
    """Rejects loopback, private, link-local, multicast, reserved, unspecified, and metadata IPs."""
    try:
        addr = ipaddress.ip_address(ip_str.split("%")[0])
    except ValueError as exc:
        raise SSRFBlockedError(f"Invalid resolved IP address '{ip_str}'.") from exc

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or not addr.is_global
    ):
        raise SSRFBlockedError(f"Destination IP '{addr}' is in a restricted/non-public network range.")

    for net in _CLOUD_METADATA_NETS:
        if addr in net:
            raise SSRFBlockedError(f"Destination IP '{addr}' is blocked by cloud metadata/internal policy.")


def default_dns_resolver(hostname: str, port: int) -> List[str]:
    """Resolves hostname to unique IP strings via socket.getaddrinfo."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise WebsiteFetchError(f"DNS resolution failed for '{hostname}': {exc}", retryable=True) from exc

    ips: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            ip_val = sockaddr[0]
            if ip_val not in ips:
                ips.append(ip_val)
    return ips


def resolve_and_validate_host(
    hostname: str,
    port: int,
    resolver: Optional[DNSResolver] = None,
) -> List[str]:
    """Validates hostname and all resolved IPs against SSRF rules."""
    host_lower = hostname.strip().lower().rstrip(".")
    if host_lower in BLOCKED_HOSTNAMES or any(host_lower.endswith(sfx) for sfx in BLOCKED_SUFFIXES):
        raise SSRFBlockedError(f"Hostname '{hostname}' is blocked by SSRF policy.")

    # Direct IP literal check
    try:
        ipaddress.ip_address(host_lower.strip("[]"))
        validate_ip_address(host_lower.strip("[]"))
        return [host_lower.strip("[]")]
    except ValueError:
        pass

    resolve_fn = resolver or default_dns_resolver
    ips = resolve_fn(host_lower, port)
    if not ips:
        raise WebsiteFetchError(f"No DNS records found for '{hostname}'.", retryable=True)

    for ip_str in ips:
        validate_ip_address(ip_str)
    return ips


def is_same_site_scope(
    candidate_hostname: str,
    root_domain: str,
    allow_subdomains: bool = True,
) -> bool:
    """Checks whether candidate_hostname falls within the registered website's allowed scope."""
    cand = candidate_hostname.lower().rstrip(".")
    root = root_domain.lower().rstrip(".")
    if cand == root:
        return True
    if allow_subdomains:
        # Strip leading www. from root to compare base domain cleanly
        base = root[4:] if root.startswith("www.") else root
        if cand == base or cand.endswith(f".{base}"):
            return True
    return False


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that connects TCP directly to a pinned IP while preserving TLS SNI."""

    def __init__(self, pinned_ip: str, sni_host: str, port: int, timeout: float) -> None:
        super().__init__(sni_host, port=port, timeout=timeout, context=ssl.create_default_context())
        self._pinned_ip = pinned_ip
        self._sni_host = sni_host

    def connect(self) -> None:
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self._sni_host)


def _pinned_http_request(
    norm: NormalizedURL,
    pinned_ip: str,
    timeout_seconds: float,
    max_bytes: int,
    headers: Dict[str, str],
) -> Tuple[int, Dict[str, str], bytes]:
    parsed = urlparse(norm.url)
    path_with_query = parsed.path or "/"
    if parsed.query:
        path_with_query = f"{path_with_query}?{parsed.query}"

    conn: http.client.HTTPConnection
    if norm.scheme == "https":
        conn = _PinnedHTTPSConnection(pinned_ip=pinned_ip, sni_host=norm.hostname, port=norm.port, timeout=timeout_seconds)
    else:
        conn = http.client.HTTPConnection(host=pinned_ip, port=norm.port, timeout=timeout_seconds)

    req_headers = {
        "Host": norm.hostname,
        "User-Agent": "AutoOps-DiscoveryBot/1.0 (+https://autoops.local/bot)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.1",
        "Accept-Encoding": "identity",
        "Connection": "close",
    }
    for k, v in headers.items():
        if k.lower() not in ("authorization", "cookie", "proxy-authorization"):
            req_headers[k] = v

    try:
        conn.request("GET", path_with_query, headers=req_headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        cl_header = resp_headers.get("content-length")
        if cl_header is not None:
            try:
                if int(cl_header) > max_bytes:
                    raise WebsiteFetchError(
                        f"Response Content-Length ({cl_header} bytes) exceeds max limit ({max_bytes} bytes)."
                    )
            except ValueError:
                pass

        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise WebsiteFetchError(
                    f"Response body exceeded max allowed size ({max_bytes} bytes)."
                )
            chunks.append(chunk)
        return resp.status, resp_headers, b"".join(chunks)
    except WebsiteFetchError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        raise WebsiteFetchError(f"Request timed out fetching '{norm.url}'.", retryable=True) from exc
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        raise WebsiteFetchError(f"Network/TLS error fetching '{norm.url}': {exc}", retryable=True) from exc
    finally:
        try:
            conn.close()
        except Exception:
            pass


def safe_http_fetch(
    url: str,
    timeout_seconds: float = 10.0,
    max_bytes: int = 2 * 1024 * 1024,
    max_redirects: int = 5,
    max_retries: int = 1,
    transport: Optional[WebsiteTransport] = None,
    resolver: Optional[DNSResolver] = None,
) -> FetchResponse:
    """
    Fetches a public HTTP/HTTPS URL with:
    - Pre-connection DNS resolution & SSRF validation
    - IP-pinned TCP connection (no DNS rebinding)
    - Per-hop redirect re-validation
    - Bounded retries on transient 5xx/timeout errors
    - Strict response size limit
    """
    current_url = url
    redirect_chain: List[str] = []

    for hop in range(max_redirects + 1):
        norm = normalize_and_validate_url(current_url)
        ips = resolve_and_validate_host(norm.hostname, norm.port, resolver=resolver)
        pinned_ip = ips[0]

        last_exc: Optional[WebsiteFetchError] = None
        status_code = 0
        resp_headers: Dict[str, str] = {}
        body = b""

        for attempt in range(max_retries + 1):
            try:
                if transport is not None:
                    safe_headers = {
                        "User-Agent": "AutoOps-DiscoveryBot/1.0",
                        "Accept": "text/html,application/xhtml+xml,application/xml,text/plain",
                    }
                    status_code, raw_hdrs, body = transport(norm.url, timeout_seconds, max_bytes, safe_headers)
                    resp_headers = {k.lower(): v for k, v in raw_hdrs.items()}
                else:
                    status_code, resp_headers, body = _pinned_http_request(
                        norm=norm,
                        pinned_ip=pinned_ip,
                        timeout_seconds=timeout_seconds,
                        max_bytes=max_bytes,
                        headers={},
                    )

                if len(body) > max_bytes:
                    raise WebsiteFetchError(f"Response exceeded max allowed size ({max_bytes} bytes).")

                if status_code >= 500 and attempt < max_retries:
                    last_exc = WebsiteFetchError(
                        f"Upstream returned HTTP {status_code}",
                        retryable=True,
                        status_code=status_code,
                    )
                    continue
                last_exc = None
                break
            except WebsiteFetchError as exc:
                last_exc = exc
                if not exc.retryable or attempt >= max_retries:
                    raise

        if last_exc is not None:
            raise last_exc

        if status_code in (301, 302, 303, 307, 308):
            location = resp_headers.get("location")
            if not location:
                raise WebsiteFetchError(f"Redirect ({status_code}) missing Location header.", status_code=status_code)
            if hop >= max_redirects:
                raise WebsiteFetchError(f"Exceeded maximum redirects ({max_redirects}).", status_code=status_code)
            next_url = urljoin(norm.url, location)
            redirect_chain.append(norm.url)
            current_url = next_url
            continue

        return FetchResponse(
            final_url=norm.url,
            status_code=status_code,
            headers=resp_headers,
            body=body,
            redirect_chain=redirect_chain,
        )

    raise WebsiteFetchError(f"Exceeded maximum redirects ({max_redirects}).")
