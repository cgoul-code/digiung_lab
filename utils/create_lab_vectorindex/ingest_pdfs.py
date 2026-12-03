"""
ingest_pdfs.py
==============
Drives ingestion from document_store.json — every entry in the JSON
must have a file that exists on disk, otherwise the script aborts.

Usage:
    python ingest_pdfs.py
    python ingest_pdfs.py --document_store ./utils/create_lab_vectorindex/document_store.json
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    load_index_from_storage,
)
from llama_index.core.schema import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from llama_index.readers.file import PDFReader, PptxReader

import requests
import docx  # python-docx — reads .docx structure (headings) for sectioning
from bs4 import BeautifulSoup
from urllib.parse import urlsplit, urlunsplit

import json_store  # locked, atomic JSON writes shared with the server
import net_guard  # SSRF guard for all server-side URL fetches

# Cap one fetched URL so a huge or endless response can't exhaust memory.
_MAX_URL_BYTES = int(os.getenv("INGEST_URL_MAX_BYTES", str(100 * 1024 * 1024)))

# Cache for parent SPA pages keyed by URL without fragment
_SPA_PAGE_CACHE: dict[str, str] = {}

# Browser-like headers. Some sites (e.g. regjeringen.no behind a CDN/WAF) return
# HTTP 403 to a bot-looking User-Agent — especially from datacenter IPs like
# Azure — so we present as a normal browser.
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "nb-NO,nb;q=0.9,no;q=0.8,en;q=0.7",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# ── Embedding model ───────────────────────────────────────────────────────────

Settings.embed_model = AzureOpenAIEmbedding(
    model=os.getenv("AZURE_OPENAI_EMBEDDINGS_MODEL"),
    deployment_name=os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT"),
    api_key=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_EMBEDDINGS_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_VERSION"),
)

Settings.text_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=128)

# ── Manifest helpers ──────────────────────────────────────────────────────────

MANIFEST_FILENAME = "_ingested_docs.json"

def _manifest_path(storage: str, name: str) -> str:
    return os.path.join(storage, name, MANIFEST_FILENAME)


def manifest_lock(storage: str, name: str):
    """Hold this for any read-modify-write of a bank's manifest."""
    return json_store.lock_for(_manifest_path(storage, name))


def _load_processed_doc_ids(storage: str, name: str) -> set[str]:
    return set(json_store.read_json(_manifest_path(storage, name), default=[]))


def _save_processed_doc_ids(storage: str, name: str, ids: set[str]) -> None:
    with manifest_lock(storage, name):
        json_store.write_json(_manifest_path(storage, name), sorted(ids))


def _update_processed_doc_ids(storage: str, name: str, add=(), remove=()) -> set[str]:
    """Add/remove keys against the manifest as it is on disk now, not against a
    copy read earlier, so a key someone else cleared in the meantime (an entry
    edited during a build) is not written back. Returns the new set."""
    with manifest_lock(storage, name):
        ids = _load_processed_doc_ids(storage, name)
        ids.difference_update(remove)
        ids.update(add)
        _save_processed_doc_ids(storage, name, ids)
        return ids

# ── Document store ────────────────────────────────────────────────────────────

class DocumentStoreValidationError(Exception):
    """Raised when document_store.json is missing, malformed, or references missing files.

    `public_message` is safe to show a client (Norwegian, no server paths);
    the exception text itself is the detailed message for the logs."""

    def __init__(self, message: str, public_message: str = "Dokumentlisten kunne ikke leses."):
        super().__init__(message)
        self.public_message = public_message


def public_error_message(e: BaseException) -> str:
    """A message about a failed document or URL that may be shown to a client:
    no exception text, so no server paths, internal addresses or stack details.
    Log the exception itself server-side."""
    if isinstance(e, DocumentStoreValidationError):
        return e.public_message
    if isinstance(e, net_guard.SSRFError):
        return ("Adressen ble avvist: bare offentlige http(s)-adresser, høyst fem "
                "omdirigeringer og begrenset størrelse er tillatt.")
    if isinstance(e, requests.HTTPError):
        status = getattr(e.response, "status_code", None)
        return f"Nettstedet svarte med HTTP {status}." if status else "Nettstedet svarte med en feil."
    if isinstance(e, requests.RequestException):
        return "Kunne ikke hente adressen (tidsavbrudd eller tilkoblingsfeil)."
    if isinstance(e, ValueError) and "(.doc)" in str(e):
        return str(e)  # our own guidance for legacy Word files
    return "Kunne ikke lese dokumentet. Detaljer står i serverloggen."


def _load_and_validate_document_store(json_path: str, index_name: str, check_urls: bool = True,
                                      data_dir: str = None) -> list[dict]:
    """
    Load document_store.json and verify every entry up front:
      - file entries  → the file must exist on disk
      - url entries   → the URL must be reachable (only when check_urls is True;
                        the incremental ingest checks these later, once it knows
                        which URLs it will actually fetch)
    Supports both the legacy flat-list format and the new dict-of-lists format:
      {"IndexName": [...], "OtherIndex": [...]}
    Raises DocumentStoreValidationError with a detailed message if anything is wrong,
    so ingestion aborts before any document is processed.
    """
    if not os.path.isfile(json_path):
        raise DocumentStoreValidationError(f"document_store.json not found at: {json_path}",
                                           "Dokumentlisten finnes ikke på serveren.")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        entries = data
    elif index_name in data:
        entries = data[index_name]
    else:
        raise DocumentStoreValidationError(
            f"Index '{index_name}' not found in {json_path}. "
            f"Available: {list(data.keys())}",
            f"Dokumentbanken «{index_name}» finnes ikke i dokumentlisten.",
        )

    logging.info("Loaded %d entries for index '%s' from %s", len(entries), index_name, json_path)

    missing = []
    for entry in entries:
        if entry.get("url"):
            continue
        filnavn = entry.get("filnavn", "")
        pdf_path = _resolve_source_path(filnavn, data_dir=data_dir, index_name=index_name)
        if not pdf_path.is_file():
            missing.append(str(pdf_path))

    if missing:
        bullet_list = "\n".join(f"  ✗ {m}" for m in missing)
        msg = (
            f"{len(missing)} file(s) listed in document_store.json do not exist on disk:\n"
            f"{bullet_list}\n"
            f"Fix the missing files and rerun."
        )
        # Still log locally so the server log keeps the audit trail
        for line in msg.splitlines():
            logging.error(line)
        names = ", ".join(os.path.basename(m) for m in missing)
        raise DocumentStoreValidationError(
            msg, f"{len(missing)} fil(er) i dokumentlisten finnes ikke på disk: {names}")

    if check_urls:
        _validate_urls(entries)

    logging.info("All %d entries verified.", len(entries))
    return entries


def _check_url(url: str, timeout: int = 15) -> tuple[bool, str]:
    """Return (ok, detail) for a single URL.
    SPA topic URLs are validated by extracting the topic (raises if it's gone);
    plain URLs are checked with HEAD, falling back to GET for servers that reject HEAD.
    """
    try:
        net_guard.assert_public_url(url)  # SSRF: no internal/metadata targets
        fragment = urlsplit(url).fragment
        if fragment and "/temabeskrivelse/" in fragment:
            # Confirms the parent page still contains this topic (also warms the cache).
            _spa_topic_text(url)
            return True, "ok"

        # SSRF-guarded, every redirect hop included; the body is never read.
        resp = net_guard.safe_request("HEAD", url, timeout=timeout, headers=_BROWSER_HEADERS,
                                      read_body=False)
        if resp.status_code >= 400:
            # Many servers don't allow HEAD (403/405) — retry with a lightweight GET.
            resp = net_guard.safe_request("GET", url, timeout=timeout, headers=_BROWSER_HEADERS,
                                          read_body=False)
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}"
        return True, "ok"
    except requests.RequestException as e:
        return False, str(e)
    except Exception as e:
        return False, str(e)


def _validate_urls(entries: list[dict], timeout: int = 15) -> None:
    """Pre-check URL reachability. Non-fatal: logs a warning for unreachable
    URLs but does NOT abort — a single blocked link (e.g. a CDN returning 403 to
    Azure's IP) shouldn't stop the whole reindex. Each entry is still attempted
    during ingestion and skipped individually on failure."""
    url_entries = [e for e in entries if e.get("url")]
    if not url_entries:
        return

    logging.info("Validating %d URL(s) in document_store.json ...", len(url_entries))
    bad: list[tuple[str, str]] = []
    for e in url_entries:
        url = e["url"]
        ok, detail = _check_url(url, timeout=timeout)
        if ok:
            logging.info("  ✓ %s", url)
        else:
            logging.warning("  ✗ %s — %s (will be retried during ingest, skipped if it still fails)", url, detail)
            bad.append((url, detail))

    if bad:
        logging.warning(
            "%d of %d URL(s) failed the pre-check and may be skipped during ingest.",
            len(bad), len(url_entries),
        )
    else:
        logging.info("All %d URL(s) reachable.", len(url_entries))


def _prune_removed_docs(storage: str, name: str, stale_keys: set[str], data_dir: str = None) -> int:
    """Delete nodes for manifest keys that are no longer in the document store.

    Removing an entry from the list is not enough on its own — its text stays
    searchable until the nodes go too. Deletion is deferred to here so the list
    can be edited and undone freely; the build is what makes it real.
    """
    persist_dir = os.path.join(storage, name)
    if not stale_keys or not os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        return 0

    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context)

    for key in stale_keys:
        # The manifest holds the raw filnavn; ingest tagged the nodes with the
        # resolved path. They match locally but can differ once DATA_DIR is in
        # play, so try both.
        candidates = [key]
        try:
            resolved = str(_resolve_source_path(key, data_dir=data_dir, index_name=name))
            if resolved != key:
                candidates.append(resolved)
        except Exception:
            pass
        for ref_id in candidates:
            try:
                index.delete_ref_doc(ref_id, delete_from_docstore=True)
            except Exception as e:
                logging.debug("No nodes for ref_doc_id %r (%s)", ref_id, e)

    index.storage_context.persist(persist_dir=persist_dir)
    return len(stale_keys)


def _entry_key(entry: dict) -> str:
    """Stable identifier used for manifest tracking."""
    if entry.get("url"):
        return entry["url"]
    return str(Path(entry.get("filnavn", "").replace("\\", os.sep)))


def _resolve_source_path(filnavn: str, data_dir: str = None, index_name: str = None) -> Path:
    """Locate a source file robustly.

    `filnavn` is stored relative (e.g. "data/<index>/<file>.pdf") and may not
    resolve against the current working directory in every environment (the
    blob bootstrap downloads data files under DATA_DIR). Try the literal path
    first, then a few DATA_DIR-based locations.
    """
    raw = filnavn.replace("\\", os.sep)
    candidates = [raw]
    base = os.path.basename(raw)
    if data_dir:
        norm = raw.replace("\\", "/")
        if norm.startswith("data/"):
            # "data/<index>/<file>" → <data_dir>/<index>/<file>
            candidates.append(os.path.join(data_dir, *norm.split("/")[1:]))
        if index_name:
            candidates.append(os.path.join(data_dir, index_name, base))
        candidates.append(os.path.join(data_dir, base))
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return Path(raw)  # fall back to literal; caller reports a clear "missing" error

# ── Index helpers ─────────────────────────────────────────────────────────────

# How many documents to insert before writing the index to disk. Small enough
# that a crash costs little rework, large enough that the O(n) persist isn't
# paid per document.
PERSIST_EVERY = 10


def _open_index(name: str, storage: str):
    """The bank's index, or None when nothing has been built yet."""
    persist_dir = os.path.join(storage, name)
    if os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        logging.info("Loading existing index from %s", persist_dir)
        return load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))
    return None


def _insert_documents(index, documents: list[Document]):
    """Insert into an already-open index, replacing any earlier version of the
    same document. Returns the index (created here when there wasn't one)."""
    if index is None:
        return VectorStoreIndex.from_documents(documents)
    for ref_id in dict.fromkeys(d.doc_id for d in documents if getattr(d, "doc_id", None)):
        try:
            index.delete_ref_doc(ref_id, delete_from_docstore=True)
        except Exception as e:
            logging.debug("Nothing to replace for ref_doc_id %r (%s)", ref_id, e)
    for doc in documents:
        index.insert(doc)
    return index


def _upsert_docs_into_index(
    name: str,
    storage: str,
    documents: list[Document],
) -> VectorStoreIndex:
    persist_dir = os.path.join(storage, name)
    os.makedirs(persist_dir, exist_ok=True)

    if os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        logging.info("Loading existing index from %s", persist_dir)
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(storage_context)
        # Replace, don't append. Re-reading a document — edited metadata, or a
        # new file uploaded under the same name — must not leave the previous
        # version's nodes behind next to the new ones.
        for ref_id in dict.fromkeys(d.doc_id for d in documents if getattr(d, "doc_id", None)):
            try:
                index.delete_ref_doc(ref_id, delete_from_docstore=True)
            except Exception as e:
                logging.debug("Nothing to replace for ref_doc_id %r (%s)", ref_id, e)
        for doc in documents:
            index.insert(doc)
    else:
        logging.info("Creating new index at %s", persist_dir)
        index = VectorStoreIndex.from_documents(documents)

    index.storage_context.persist(persist_dir=persist_dir)
    return index

# ── DOCX loading ──────────────────────────────────────────────────────────────

# A heading-less run longer than this many characters is split into its own
# locatable section, so citations don't all point at one giant block.
_DOCX_SECTION_CHARS = 1500


def _is_docx_heading(style_name: str) -> bool:
    """True for Word heading/title styles, including the Norwegian names Word
    assigns when the UI language is Norwegian."""
    s = (style_name or "").strip().lower()
    return (s.startswith("heading") or s.startswith("overskrift")
            or s in ("title", "tittel", "subtitle", "undertittel"))


def _docx_blocks(path) -> list[tuple[str, str]]:
    """(text, style_name) for every non-empty paragraph in a .docx, in order."""
    document = docx.Document(str(path))
    out = []
    for p in document.paragraphs:
        text = (p.text or "").strip()
        if text:
            out.append((text, (p.style.name if p.style else "") or ""))
    return out


def docx_full_text(path) -> str:
    """All paragraph text of a .docx as one string (for metadata derivation)."""
    return "\n\n".join(t for t, _ in _docx_blocks(path)).strip()


def _load_docx_sections(path) -> list[Document]:
    """Read a .docx into one Document per section, so a citation points at a
    section rather than the whole file. Sections break at Word heading styles;
    a document with no headings is grouped into ~fixed-size blocks instead. Each
    section gets a running `page_label` locator (like a PDF page), and its
    heading leads the text so the retrieved excerpt names the section."""
    blocks = _docx_blocks(path)

    sections: list[dict] = []
    cur = {"title": "", "lines": []}
    any_heading = False
    for text, style in blocks:
        if _is_docx_heading(style):
            any_heading = True
            if cur["title"] or cur["lines"]:
                sections.append(cur)
            cur = {"title": text, "lines": []}
        else:
            cur["lines"].append(text)
    if cur["title"] or cur["lines"]:
        sections.append(cur)

    if not any_heading:
        sections = []
        block, size = [], 0
        for text, _ in blocks:
            block.append(text)
            size += len(text)
            if size >= _DOCX_SECTION_CHARS:
                sections.append({"title": "", "lines": block})
                block, size = [], 0
        if block:
            sections.append({"title": "", "lines": block})

    docs: list[Document] = []
    for i, sec in enumerate(sections, start=1):
        body = "\n\n".join(sec["lines"]).strip()
        title = sec["title"].strip()
        text = (title + "\n\n" + body).strip() if title else body
        if text:
            docs.append(Document(text=text, metadata={"page_label": str(i)}))
    if not docs:
        raise ValueError(
            "Fant ingen tekst i DOCX-dokumentet (kan være tomt eller bare bilder)."
        )
    return docs


# ── PDF loading ───────────────────────────────────────────────────────────────

def _apply_entry_metadata(doc: Document, entry: dict, source: str, filename: str) -> None:
    doc.metadata["source_file"]       = source
    doc.metadata["filename"]          = filename
    doc.metadata["tittel"]            = entry.get("tittel") or ""
    doc.metadata["publisert_arstall"] = entry.get("publisert_arstall")
    doc.metadata["publisert_av"]      = (entry.get("publisert_av") or "").strip()
    doc.metadata["type_kilde"]        = entry.get("type_kilde") or ""
    doc.metadata["malgruppe"]         = entry.get("malgruppe") or ""
    doc.metadata["antall_deltakere"]  = entry.get("antall_deltakere") or ""
    doc.metadata["segment"]           = entry.get("segment") or ""
    doc.metadata["dokumentkategori"]  = entry.get("dokumentkategori") or ""
    doc.metadata["oppsummering"]      = entry.get("oppsummering") or ""
    doc.metadata["kilde_url"]         = entry.get("kilde_url") or ""
    # For materialized sources: "pdf" (kilde_url is the real PDF → #page links)
    # or "html" (kilde_url is a web page → text-fragment links). Empty otherwise.
    doc.metadata["kilde_type"]        = entry.get("kilde_type") or ""
    # Administrative only: it says how the document is filed, not what it says,
    # so it must not colour the embedding. The nodes inherit this from the
    # document when it is split.
    doc.excluded_embed_metadata_keys = sorted(
        set(doc.excluded_embed_metadata_keys) | {"dokumentkategori"}
    )


def _http_get(url: str) -> str:
    # SSRF-guarded: validates the target and every redirect hop.
    resp = net_guard.safe_get(url, headers=_BROWSER_HEADERS, timeout=30, max_bytes=_MAX_URL_BYTES)
    resp.raise_for_status()
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    return resp.text


def _spa_topic_text(url: str) -> tuple[str, str]:
    """
    For helsenorge.no/.../hvaerinnafor/#/temabeskrivelse/<slug> URLs the topic
    body is embedded as JSON inside the parent page. Fetch the parent (cached)
    and extract the matching topic object's title + ingress1 + ingress2.
    Returns (title, body_text).
    """
    parts = urlsplit(url)
    fragment = parts.fragment  # e.g. "/temabeskrivelse/<slug>"
    if not fragment.startswith("/"):
        fragment = "/" + fragment
    parent_url = urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))

    html = _SPA_PAGE_CACHE.get(parent_url)
    if html is None:
        html = _http_get(parent_url)
        _SPA_PAGE_CACHE[parent_url] = html

    needle = f'"urlPath":"{fragment}"'
    idx = html.find(needle)
    if idx < 0:
        raise ValueError(f"Topic {fragment} not found in parent page {parent_url}")

    # Walk backwards to the opening '{' of this object, then bracket-balance forward.
    start = html.rfind("{", 0, idx)
    if start < 0:
        raise ValueError(f"Could not locate topic object start for {fragment}")

    depth = 0
    in_str = False
    escape = False
    end = -1
    for i in range(start, len(html)):
        ch = html[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
    if end < 0:
        raise ValueError(f"Could not locate topic object end for {fragment}")

    obj = json.loads(html[start:end])
    title = (obj.get("title") or "").strip()
    ingress1 = (obj.get("ingress1") or "").strip()
    ingress2 = (obj.get("ingress2") or "").strip()
    body = "\n\n".join(p for p in (title, ingress1, ingress2) if p)
    if not body:
        raise ValueError(f"Topic {fragment} has no extractable text")
    return title, body


def _pdf_url_as_documents(content: bytes, entry: dict, url: str) -> list[Document]:
    """Extract text from a PDF fetched over HTTP, one Document per page.

    Without this, a URL that serves a PDF would be parsed as HTML and the raw
    PDF object structure (endobj, <</ArtBox…) would leak into the chunk text.
    """
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        pages = PDFReader().load_data(file=tmp_path)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass

    enriched = dict(entry)
    for page_doc in pages:
        page_doc.doc_id = url
        _apply_entry_metadata(page_doc, enriched, source=url, filename=url)
        page_doc.metadata["url"] = url
    if not pages:
        raise ValueError(f"No text extracted from PDF at {url}")
    return pages


def _fetch_url_as_document(entry: dict) -> list[Document]:
    """Fetch a URL and return Document(s).

    Routes by content type: PDFs are extracted page-by-page with PDFReader,
    everything else is treated as HTML and cleaned to plain text.
    """
    url = entry["url"]

    # SPA hash-fragment URLs (helsenorge "hvaerinnafor") need special handling
    fragment = urlsplit(url).fragment
    if fragment and "/temabeskrivelse/" in fragment:
        page_title, text = _spa_topic_text(url)
        enriched = dict(entry)
        if not enriched.get("tittel"):
            enriched["tittel"] = page_title
        doc = Document(text=text, doc_id=url)
        _apply_entry_metadata(doc, enriched, source=url, filename=url)
        doc.metadata["url"] = url
        return [doc]

    # SSRF-guarded: validates the target and every redirect hop, caps the body.
    resp = net_guard.safe_get(url, timeout=30, headers=_BROWSER_HEADERS, max_bytes=_MAX_URL_BYTES)
    resp.raise_for_status()

    # A URL that serves a PDF (by header or magic bytes) must be parsed as a PDF,
    # not as HTML — otherwise the raw PDF byte-stream becomes the chunk text.
    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "application/pdf" in content_type or resp.content[:5] == b"%PDF-":
        return _pdf_url_as_documents(resp.content, entry, url)

    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text(separator="\n", strip=True)
    if not text.strip():
        raise ValueError(f"No textual content extracted from {url}")

    page_title = ""
    if soup.title and soup.title.string:
        page_title = soup.title.string.strip()
    elif soup.find("h1"):
        page_title = soup.find("h1").get_text(strip=True)

    enriched = dict(entry)
    if not enriched.get("tittel"):
        enriched["tittel"] = page_title

    doc = Document(text=text, doc_id=url)
    _apply_entry_metadata(doc, enriched, source=url, filename=url)
    doc.metadata["url"] = url
    return [doc]


def load_entry_as_documents(entry: dict, data_dir: str = None, index_name: str = None) -> list[Document]:
    """
    Build Document(s) for a single document_store entry. Supports two formats:
      - File entry: {"filnavn": "...pdf", ...} → one Document per page
      - URL entry:  {"url": "https://...", "method": "GET"} → one Document per URL
    """
    if entry.get("url"):
        return _fetch_url_as_document(entry)

    filnavn = entry.get("filnavn", "")
    pdf_path = _resolve_source_path(filnavn, data_dir=data_dir, index_name=index_name)

    suffix = pdf_path.suffix.lower()
    if suffix == ".doc":
        # Legacy binary Word — nothing here reads it; fail with guidance rather
        # than hand it to the PDF reader and error cryptically.
        raise ValueError(
            "Gammelt Word-format (.doc) støttes ikke — konverter dokumentet til "
            ".docx og last det opp på nytt."
        )
    if suffix == ".docx":
        # Modern zip-based Word, split into sections for precise citations.
        pages: list[Document] = _load_docx_sections(pdf_path)
    elif suffix in (".pptx", ".ppt"):
        pages = PptxReader().load_data(file=pdf_path)
    else:
        pages = PDFReader().load_data(file=pdf_path)

    for page_doc in pages:
        page_doc.doc_id = str(pdf_path)
        _apply_entry_metadata(page_doc, entry, source=str(pdf_path), filename=pdf_path.name)

    return pages

# ── Main incremental ingestion ────────────────────────────────────────────────

def run_incremental_ingest(
    storage: str,
    name: str,
    document_store_path: str,
    on_progress=None,
    check_urls: bool = True,
    data_dir: str = None,
):
    """Incrementally ingest entries. If on_progress is supplied it is called
    with dict events: {event, key, tittel, index, total, message?}."""
    def _emit(ev):
        if on_progress:
            try:
                on_progress(ev)
            except Exception:
                logging.warning("on_progress callback raised", exc_info=True)

    # Load + validate. Files are checked here (local, instant); URLs wait until
    # the manifest tells us which ones are actually going to be fetched.
    entries = _load_and_validate_document_store(document_store_path, name, check_urls=False,
                                                data_dir=data_dir)

    processed = _load_processed_doc_ids(storage, name)

    # Reconcile first: anything the manifest still lists but the document store
    # no longer contains was deleted from the list and must leave the index too.
    stale = processed - {_entry_key(e) for e in entries}
    if stale:
        logging.info("Pruning %d document(s) removed from the list", len(stale))
        pruned = _prune_removed_docs(storage, name, stale, data_dir=data_dir)
        processed -= stale
        _update_processed_doc_ids(storage, name, remove=stale)
        _emit({"event": "pruned", "count": pruned,
               "message": f"Fjernet {pruned} slettet dokument(er) fra dokumentbanken"})

    if check_urls:
        # Only what this run will fetch. Links already in the manifest are
        # skipped below without a network call, so probing them would cost a
        # timeout each and report failures that never affect the outcome.
        _validate_urls([e for e in entries if _entry_key(e) not in processed])

    total = len(entries)
    logging.info("Found %d entries in document store, %d already ingested", total, len(processed))
    _emit({"event": "start", "total": total, "already_ingested": len(processed)})

    new_count = 0
    failed_count = 0
    index = _open_index(name, storage)
    persist_dir = os.path.join(storage, name)
    pending: list[dict] = []   # inserted into the open index, not yet on disk

    def _flush():
        """Write the index, then record the batch as ingested.

        The order matters: a manifest written before the persist would, after a
        crash, claim documents the index never received — and they would then be
        skipped forever.

        This is a durability checkpoint, not progress. Progress is reported as
        each document is read and embedded, which is where the time actually
        goes; batching that reporting made the bar jump in tens."""
        if not pending or index is None:
            return
        os.makedirs(persist_dir, exist_ok=True)
        index.storage_context.persist(persist_dir=persist_dir)
        keys = [item["key"] for item in pending]
        processed.update(keys)
        _update_processed_doc_ids(storage, name, add=keys)
        logging.info("  ✓ Persisted %d document(s)", len(pending))
        _emit({"event": "saved", "count": len(pending), "total": total,
               "message": f"Lagret {len(pending)} dokument(er)"})
        pending.clear()

    for idx, entry in enumerate(entries):
        key = _entry_key(entry)
        tittel = entry.get("tittel") or key

        if key in processed:
            logging.info("Skip (already ingested): %s", key)
            _emit({"event": "skip", "index": idx, "total": total, "key": key, "tittel": tittel})
            continue

        logging.info("Ingesting: %s", tittel)
        _emit({"event": "doc_start", "index": idx, "total": total, "key": key, "tittel": tittel})
        try:
            pages = load_entry_as_documents(entry, data_dir=data_dir, index_name=name)
            logging.info("  → %d document(s) loaded", len(pages))
            index = _insert_documents(index, pages)
            pending.append({"key": key, "tittel": tittel, "index": idx})
            new_count += 1
            logging.info("  ✓ Done")
            _emit({"event": "doc_done", "index": idx, "total": total, "key": key, "tittel": tittel})
            if len(pending) >= PERSIST_EVERY:
                _flush()
        except requests.HTTPError as e:
            failed_count += 1
            logging.warning("  ✗ Skipping %s: %s", key, e)
            _emit({"event": "doc_skipped", "index": idx, "total": total, "key": key, "tittel": tittel,
                   "message": public_error_message(e)})
        except Exception as e:
            failed_count += 1
            logging.error("  ✗ Failed for %s; will retry on next run", key, exc_info=True)
            _emit({"event": "doc_failed", "index": idx, "total": total, "key": key, "tittel": tittel,
                   "message": public_error_message(e)})

    _flush()

    logging.info("Ingestion complete. Total ingested: %d / %d", len(processed), total)
    _emit({"event": "done", "total": total, "new": new_count, "failed": failed_count, "processed": len(processed)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into a vector index")
    parser.add_argument("--storage",        default="./blobstorage/chatbot",                          help="Root storage folder for the index")
    parser.add_argument("--name",           default="DigiUng_lab",                                            help="Index name (subfolder under storage)")
    parser.add_argument("--document_store", default="./utils/create_lab_vectorindex/document_store.json", help="Path to document_store.json")
    parser.add_argument("--no-url-check", dest="check_urls", action="store_false", help="Skip the up-front reachability check of url entries")
    args = parser.parse_args()

    try:
        run_incremental_ingest(
            storage=args.storage,
            name=args.name,
            document_store_path=args.document_store,
            check_urls=args.check_urls,
        )
    except DocumentStoreValidationError:
        # Message was already logged in detail; exit cleanly without a traceback
        sys.exit(1)
