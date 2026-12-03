"""SSRF-safe outbound HTTP helpers.

Any server-side fetch of a caller-influenced URL must go through here, so it can't
be aimed at internal, loopback, link-local or cloud-metadata addresses. On Azure
the instance metadata service (169.254.169.254) will hand out managed-identity
tokens to anything that can make it issue a request, and the platform endpoint
168.63.129.16 is reachable from every VM, so an unguarded server-side fetch is a
token-exfiltration primitive.

What the guard does:
- Only http(s) URLs. The host must resolve, and every address it resolves to
  must be globally routable (`ipaddress.is_global`). That rules out private,
  loopback, link-local (169.254.0.0/16, fe80::/10), CGNAT (100.64.0.0/10),
  unique-local IPv6 (fc00::/7) and reserved ranges. 168.63.129.16 is denied
  explicitly because it is a public address. IPv4-mapped IPv6 addresses are
  checked as the IPv4 address they carry.
- Redirects are followed manually and every hop is re-validated, so a public
  URL can't 302 to an internal one.
- DNS rebinding: the connection itself re-resolves and re-validates the host
  and connects to a validated IP (TLS still verifies the hostname), so a
  record that flips between the check and the connect is caught.
- Proxies from the environment (HTTP(S)_PROXY) are ignored, because a proxy
  would make the connection itself and bypass the connect-time check. Set
  NET_GUARD_ALLOW_PROXY=1 to use them anyway (e.g. a CLI behind a corporate
  proxy); then only the per-hop pre-check applies.
"""

import os

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

# Follow at most this many redirects before giving up.
_MAX_REDIRECTS = 5

# Redirect status codes we follow manually (so each hop is re-validated).
_REDIRECT_CODES = (301, 302, 303, 307, 308)

# Public addresses that must never be fetched anyway.
_DENY_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "168.63.129.16/32",   # Azure platform endpoint (wireserver / DNS / health probes)
    "100.64.0.0/10",      # CGNAT shared address space
    "169.254.0.0/16",     # link-local, incl. instance metadata 169.254.169.254
    "fc00::/7",           # IPv6 unique-local
    "fe80::/10",          # IPv6 link-local
    "::1/128",            # IPv6 loopback
))


class SSRFError(ValueError):
    """A URL was rejected because it is not an allowed (public) http(s) target.

    The exception text may name the resolved address; log it, but show
    clients PUBLIC_MESSAGE so the API can't be used to resolve internal names."""


PUBLIC_MESSAGE = ("Adressen ble avvist: bare offentlige http(s)-adresser, høyst fem "
                  "omdirigeringer og begrenset størrelse er tillatt.")


def is_blocked_ip(ip: str) -> bool:
    """True when `ip` is not a public address we may connect to."""
    addr = ipaddress.ip_address(ip.split("%", 1)[0])  # drop an IPv6 zone id
    if addr.version == 6:
        mapped = addr.ipv4_mapped or addr.sixtofour
        if mapped is not None:
            addr = mapped
    if any(addr in net for net in _DENY_NETWORKS if net.version == addr.version):
        return True
    return (not addr.is_global) or addr.is_multicast or addr.is_reserved or addr.is_unspecified


def resolve_public(host: str, port: int | None = None) -> list[str]:
    """Resolve `host` and return its addresses. Raise SSRFError when it can't be
    resolved or when ANY of its addresses is blocked."""
    try:
        infos = socket.getaddrinfo(host, port)
    except socket.gaierror as e:
        raise SSRFError(f"Kunne ikke slå opp vertsnavn: {host}") from e
    ips = list(dict.fromkeys(info[4][0] for info in infos))
    if not ips:
        raise SSRFError(f"Ingen IP-adresse for vertsnavn: {host}")
    for ip in ips:
        if is_blocked_ip(ip):
            raise SSRFError(f"Blokkert intern adresse ({ip}) for {host}")
    return ips


def _assert_host_public(host: str) -> None:
    resolve_public(host)


def assert_public_url(url: str) -> None:
    """Raise SSRFError unless `url` is an http(s) URL whose host resolves only to
    public IP addresses. Use this before any server-side fetch of a URL that a
    caller can influence."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise SSRFError("Bare http- og https-URL-er støttes")
    if not parsed.hostname:
        raise SSRFError("URL mangler vertsnavn")
    _assert_host_public(parsed.hostname)


# ── Connect-time pinning (DNS rebinding) ─────────────────────────────────────

class _PinnedMixin:
    """Re-resolve and validate the host when the socket is opened, then connect
    to the validated IP. `self.host` is left alone, so the Host header, SNI and
    certificate verification still use the hostname."""

    def _new_conn(self):
        if getattr(self, "_tunnel_host", None) is not None:
            return super()._new_conn()  # through a proxy (NET_GUARD_ALLOW_PROXY)
        host = self._dns_host
        last_error = None
        # Every address is validated; try them in turn like create_connection
        # does, so an unreachable IPv6 address falls back to IPv4.
        for ip in resolve_public(host, self.port):
            self._dns_host = ip
            try:
                return super()._new_conn()
            except (NewConnectionError, ConnectTimeoutError) as e:
                last_error = e
        raise last_error


class _PinnedHTTPConnection(_PinnedMixin, HTTPConnection):
    pass


class _PinnedHTTPSConnection(_PinnedMixin, HTTPSConnection):
    pass


class _PinnedHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PinnedHTTPConnection


class _PinnedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PinnedHTTPSConnection


class _GuardedAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _PinnedHTTPPool, "https": _PinnedHTTPSPool}


def _session() -> requests.Session:
    s = requests.Session()
    s.trust_env = os.getenv("NET_GUARD_ALLOW_PROXY", "").lower() in ("1", "true", "yes")
    adapter = _GuardedAdapter()
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


def _read_capped(resp, max_bytes):
    chunks, total = [], 0
    for chunk in resp.iter_content(64 * 1024):
        total += len(chunk)
        if total > max_bytes:
            resp.close()
            raise SSRFError(f"Svaret er for stort (> {max_bytes} bytes)")
        chunks.append(chunk)
    resp._content = b"".join(chunks)
    resp._content_consumed = True


def safe_request(method, url, *, headers=None, timeout=30, max_bytes=None, read_body=True):
    """SSRF-guarded request. Validates the URL and every redirect hop, caps
    redirects, pins each connection to a validated IP and, when `max_bytes` is
    set, reads at most that many bytes of the body (raising SSRFError if
    exceeded). With `read_body` the returned ``requests.Response`` has its body
    loaded, so ``.content`` / ``.text`` work; without it the body is not read
    and the response is closed (status and headers only).

    Raises SSRFError for a disallowed target or oversized body, and propagates
    the usual ``requests`` exceptions for network/HTTP failures.
    """
    current = url
    with _session() as session:
        for _ in range(_MAX_REDIRECTS + 1):
            assert_public_url(current)
            resp = session.request(method, current, headers=headers, timeout=timeout,
                                   allow_redirects=False, stream=True)
            location = resp.headers.get("Location")
            if resp.status_code in _REDIRECT_CODES and location:
                resp.close()
                current = urljoin(current, location)
                continue
            if not read_body:
                resp.close()
            elif max_bytes is not None:
                _read_capped(resp, max_bytes)
            else:
                _ = resp.content  # force the body to load while the connection is open
            return resp
    raise SSRFError("For mange omdirigeringer")


def safe_get(url, *, headers=None, timeout=30, max_bytes=None):
    """SSRF-guarded GET with the body loaded. See `safe_request`."""
    return safe_request("GET", url, headers=headers, timeout=timeout, max_bytes=max_bytes)
