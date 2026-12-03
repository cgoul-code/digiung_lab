"""SSRF guard (audit C2, M8): net_guard itself and every server-side URL fetch
that goes through it (ingest, URL pre-check, materialize, fetch-url,
derive-metadata). HTTP is stubbed with `responses`; DNS with a fake resolver."""
import socket

import pytest
import requests
import responses

import net_guard
from tests.conftest import write_store
from tests.pdf_fixtures import make_pdf
import utils.create_lab_vectorindex.ingest_pdfs as ingest_pdfs
import utils.create_lab_vectorindex.materialize_sources as materialize
from server import config

PUBLIC_IP = "93.184.215.14"

# hostname → IPs the fake resolver returns
DNS = {
    "public.example": [PUBLIC_IP],
    "other.example": ["93.184.215.15"],
    "internal.example": ["10.0.0.5"],
    "mixed.example": [PUBLIC_IP, "192.168.1.1"],
    "metadata.example": ["169.254.169.254"],
}


@pytest.fixture
def fake_dns(monkeypatch):
    real = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if host in DNS:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0)) for ip in DNS[host]]
        try:
            socket.inet_pton(socket.AF_INET6 if ":" in host else socket.AF_INET, host.split("%")[0])
        except OSError:
            raise socket.gaierror(f"unknown host {host}") from None
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return DNS


# ── is_blocked_ip ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ip", [
    "10.1.2.3", "172.16.0.1", "192.168.0.1", "127.0.0.1",
    "100.64.0.1", "100.127.255.254",          # CGNAT
    "169.254.169.254", "169.254.0.1",         # link-local / IMDS
    "168.63.129.16",                          # Azure platform endpoint
    "0.0.0.0", "224.0.0.1", "240.0.0.1",
    "::1", "::", "fe80::1", "fe80::1%eth0", "fc00::1", "fd12:3456::1",
    "::ffff:10.0.0.1", "::ffff:169.254.169.254", "2002:a00:1::",  # mapped / 6to4 → 10.0.0.1
])
def test_blocked_ips(ip):
    assert net_guard.is_blocked_ip(ip)


@pytest.mark.parametrize("ip", [PUBLIC_IP, "8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8"])
def test_public_ips_allowed(ip):
    assert not net_guard.is_blocked_ip(ip)


def test_assert_public_url(fake_dns):
    net_guard.assert_public_url("https://public.example/x")
    for url in ("http://internal.example/", "http://mixed.example/", "http://metadata.example/",
                "http://168.63.129.16/", "http://[::1]/", "http://100.64.0.1/",
                "ftp://public.example/", "file:///etc/passwd", "http:///nohost", "http://nope.example/"):
        with pytest.raises(net_guard.SSRFError):
            net_guard.assert_public_url(url)


# ── safe_get / safe_request ───────────────────────────────────────────────────

@responses.activate
def test_safe_get_follows_public_redirects(fake_dns):
    responses.get("http://public.example/a", status=302, headers={"Location": "https://other.example/b"})
    responses.get("https://other.example/b", body=b"hello")
    assert net_guard.safe_get("http://public.example/a").content == b"hello"


@responses.activate
@pytest.mark.parametrize("target", ["http://internal.example/", "http://169.254.169.254/latest/meta-data/",
                                    "http://168.63.129.16/", "http://[fd00::1]/"])
def test_safe_get_blocks_redirect_to_internal(fake_dns, target):
    responses.get("http://public.example/a", status=301, headers={"Location": target})
    with pytest.raises(net_guard.SSRFError):
        net_guard.safe_get("http://public.example/a")
    assert [c.request.url for c in responses.calls] == ["http://public.example/a"]


@responses.activate
def test_safe_head_does_not_read_body(fake_dns):
    responses.head("http://public.example/a", status=302, headers={"Location": "http://internal.example/"})
    with pytest.raises(net_guard.SSRFError):
        net_guard.safe_request("HEAD", "http://public.example/a", read_body=False)


@responses.activate
def test_safe_get_caps_body(fake_dns):
    responses.get("http://public.example/big", body=b"x" * 2000)
    with pytest.raises(net_guard.SSRFError):
        net_guard.safe_get("http://public.example/big", max_bytes=1000)


def test_dns_rebinding_is_caught_at_connect(monkeypatch):
    """The pre-check sees a public IP; the connection's own lookup then gets a
    loopback address. The guard must refuse to connect."""
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    answers = iter([[PUBLIC_IP], ["127.0.0.1"]])

    def getaddrinfo(host, port, *args, **kwargs):
        assert host == "rebind.example"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0)) for ip in next(answers)]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    connected = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: connected.append(addr))
    with pytest.raises((net_guard.SSRFError, requests.RequestException)) as exc:
        net_guard.safe_get("http://rebind.example/")
    assert "127.0.0.1" in str(exc.value)
    assert connected == []


def test_dns_rebinding_is_caught_even_with_a_proxy_configured(monkeypatch):
    """Review #7: an env proxy would make the connection and skip the
    connect-time check, so the guard ignores env proxies by default."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
    monkeypatch.delenv("NET_GUARD_ALLOW_PROXY", raising=False)
    answers = iter([[PUBLIC_IP], ["127.0.0.1"]])

    def getaddrinfo(host, port, *args, **kwargs):
        assert host == "rebind.example", host  # never the proxy
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0)) for ip in next(answers)]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    connected = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: connected.append(addr))
    with pytest.raises((net_guard.SSRFError, requests.RequestException)) as exc:
        net_guard.safe_get("http://rebind.example/")
    assert "127.0.0.1" in str(exc.value)
    assert connected == []


def test_pinned_connection_tries_every_validated_address(monkeypatch):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    v6, v4 = "2606:4700:4700::1111", PUBLIC_IP

    def getaddrinfo(host, port, *args, **kwargs):
        if host == "dual.example":
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (v6, port or 0, 0, 0)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", (v4, port or 0))]
        tried.append(host)  # urllib3 looks up the pinned IP literal before connecting
        fam = socket.AF_INET6 if ":" in host else socket.AF_INET
        addr = (host, port or 0, 0, 0) if fam == socket.AF_INET6 else (host, port or 0)
        return [(fam, socket.SOCK_STREAM, 6, "", addr)]

    tried = []
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)

    def refuse(self, addr):
        raise OSError("unreachable")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    with pytest.raises(requests.ConnectionError):
        net_guard.safe_get("http://dual.example/")
    assert tried[:2] == [v6, v4]


# ── ingest_pdfs ──────────────────────────────────────────────────────────────

@responses.activate
def test_ingest_url_fetch_blocks_internal_and_redirects(fake_dns):
    with pytest.raises(net_guard.SSRFError):
        ingest_pdfs._fetch_url_as_document({"url": "http://internal.example/secret"})
    responses.get("http://public.example/r", status=302,
                  headers={"Location": "http://169.254.169.254/metadata/identity/oauth2/token"})
    with pytest.raises(net_guard.SSRFError):
        ingest_pdfs._fetch_url_as_document({"url": "http://public.example/r"})
    assert len(responses.calls) == 1


@responses.activate
def test_ingest_url_fetch_public_html(fake_dns):
    responses.get("https://public.example/side",
                  body="<html><title>Tittel</title><body><main>Innhold her</main></body></html>",
                  content_type="text/html; charset=utf-8")
    docs = ingest_pdfs._fetch_url_as_document({"url": "https://public.example/side"})
    assert docs[0].text == "Innhold her"
    assert docs[0].metadata["url"] == "https://public.example/side"


@responses.activate
def test_url_precheck_does_not_follow_redirect_to_internal(fake_dns):
    responses.head("http://public.example/p", status=302, headers={"Location": "http://internal.example/"})
    ok, detail = ingest_pdfs._check_url("http://public.example/p")
    assert not ok and "Blokkert" in detail
    assert len(responses.calls) == 1
    responses.head("http://public.example/ok", status=405)
    responses.get("http://public.example/ok", body=b"fine")
    assert ingest_pdfs._check_url("http://public.example/ok") == (True, "ok")


# ── materialize_sources ──────────────────────────────────────────────────────

@responses.activate
def test_materialize_fetch_blocks_redirect_to_internal(fake_dns):
    responses.get("http://public.example/doc.pdf", status=307, headers={"Location": "http://10.0.0.1/doc.pdf"})
    with pytest.raises(net_guard.SSRFError):
        materialize._fetch_as_pdf("http://public.example/doc.pdf")


@responses.activate
def test_materialize_index_downloads_public_pdf(fake_dns, paths):
    pdf = make_pdf(["Nedlastet rapport"])
    responses.get("https://public.example/rapport.pdf", body=pdf, content_type="application/pdf")
    write_store(paths, {"b": [{"tittel": "R", "url": "https://public.example/rapport.pdf"},
                              {"tittel": "Intern", "url": "http://internal.example/x.pdf"}]})
    summary = materialize.materialize_index(str(paths.document_store), "b", str(paths.data_dir),
                                            push_blob=False)
    assert summary["converted"] == 1 and summary["failed"] == 1
    from tests.conftest import read_store
    entries = read_store(paths)["b"]
    assert entries[0]["kilde_url"] == "https://public.example/rapport.pdf"
    assert "url" not in entries[0]
    assert entries[1]["url"] == "http://internal.example/x.pdf"
    fname = entries[0]["filnavn"].rsplit("/", 1)[1]
    assert (paths.data_dir / "b" / fname).read_bytes() == pdf


# ── HTTP endpoints ───────────────────────────────────────────────────────────

@responses.activate
async def test_fetch_url_endpoint_blocks_redirect_to_internal(client, fake_dns):
    responses.get("http://public.example/a.pdf", status=302, headers={"Location": "http://127.0.0.1/a.pdf"})
    resp = await client.get("/admin/fetch-url?url=http://public.example/a.pdf")
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": net_guard.PUBLIC_MESSAGE}


async def test_fetch_url_endpoint_does_not_reveal_internal_ips(client, fake_dns):
    resp = await client.get("/admin/fetch-url?url=http://internal.example/")
    assert resp.status_code == 400
    assert "10.0.0.5" not in await resp.get_data(as_text=True)


@responses.activate
async def test_fetch_url_endpoint_public_pdf(client, fake_dns):
    responses.get("http://public.example/a.pdf", body=b"%PDF-1.4 x", content_type="application/pdf")
    resp = await client.get("/admin/fetch-url?url=http://public.example/a.pdf")
    assert resp.status_code == 200
    assert await resp.get_data() == b"%PDF-1.4 x"


@responses.activate
async def test_derive_metadata_from_internal_url_entry_is_blocked(client, qs, paths, fake_dns, fake_llm):
    write_store(paths, {"b": [{"tittel": "Intern", "url": "http://internal.example/admin"}]})
    resp = await client.post("/admin/derive-metadata",
                             json={"index_name": "b", "key": "http://internal.example/admin"})
    assert resp.status_code == 502
    assert fake_llm.calls == []
    assert len(responses.calls) == 0


@responses.activate
def test_ingest_error_events_do_not_leak_internal_addresses(fake_dns, qs, paths):
    write_store(paths, {"b": [{"tittel": "Intern", "url": "http://internal.example/x"}]})
    events = []
    ingest_pdfs.run_incremental_ingest(storage=config.INDEX_STORAGE, name="b",
                                       document_store_path=config.DOCUMENT_STORE_PATH,
                                       data_dir=config.DATA_DIR, check_urls=False, on_progress=events.append)
    (failed,) = [e for e in events if e["event"] in ("doc_failed", "doc_skipped")]
    assert "10.0.0.5" not in failed["message"] and failed["message"].startswith("Adressen ble avvist")
