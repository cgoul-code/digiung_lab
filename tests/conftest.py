"""Shared test harness for query_server.

Import-time side effects in query_server.py (load_dotenv, Settings.* built from
env, path constants, the Quart app) are handled without touching production
code:

1. Before anything imports query_server, this module points every Azure
   OpenAI variable at a dummy value, so `load_dotenv()` (which never overrides
   a variable that is already set) cannot pull real settings from `.env`.
   The real values are kept in REAL_AZURE_ENV for the opt-in azure tests.
2. Blob sync is forced off and the App Service markers are removed, so the
   module runs in "local" mode.
3. Per test, the `qs` fixture monkeypatches the module globals that hold paths
   (INDEX_STORAGE, DATA_DIR, DOCUMENT_STORE_PATH, SETTINGS_DIR, *_STORE_PATH,
   USER_HISTORY_DIR) to a fresh tmp dir, swaps the LlamaIndex Settings for a
   deterministic fake embedding + MockLLM, replaces the two LangChain chat
   models with FakeChatLLM, and gives every in-process registry a fresh dict.
4. Outbound network connections are refused for every test that is not marked
   `azure`, so a forgotten mock fails loudly instead of calling Azure.
"""
from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import math
import os
import re
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── 1. Environment, before query_server is imported ──────────────────────────

try:
    from dotenv import dotenv_values
    REAL_AZURE_ENV = {
        k: v for k, v in dotenv_values(REPO_ROOT / ".env").items()
        if k.startswith("AZURE_OPENAI") and v
    }
except Exception:  # no .env (CI) or unreadable
    REAL_AZURE_ENV = {}

DUMMY_AZURE_ENV = {
    "AZURE_OPENAI_API_KEY": "test-key",
    "AZURE_OPENAI_ENDPOINT": "https://azure-openai.invalid/",
    "AZURE_OPENAI_API_VERSION": "2024-02-01",
    "AZURE_OPENAI_MODEL": "gpt-4o-mini",
    # Must be a model name the LlamaIndex AzureOpenAI class knows.
    "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4o-mini",
    "AZURE_OPENAI_EXTRACT_DEPLOYMENT": "test-extract",
    "AZURE_OPENAI_AGGREGATE_DEPLOYMENT": "test-aggregate",
    # Must be a valid OpenAIEmbeddingModelType value.
    "AZURE_OPENAI_EMBEDDINGS_MODEL": "text-embedding-3-small",
    "AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT": "test-embeddings",
    "AZURE_OPENAI_EMBEDDINGS_API_KEY": "test-key",
    "AZURE_OPENAI_EMBEDDINGS_ENDPOINT": "https://azure-openai.invalid/",
    "AZURE_OPENAI_EMBEDDINGS_API_VERSION": "2024-02-01",
}
# Any other AZURE_OPENAI_* key in .env gets a dummy too, so none can leak in.
for _k in REAL_AZURE_ENV:
    DUMMY_AZURE_ENV.setdefault(_k, "test-dummy")
os.environ.update(DUMMY_AZURE_ENV)

for _k in ("WEBSITE_SITE_NAME", "FUNCTIONS_WORKER_RUNTIME", "CONNECTION_STRING", "CONTAINER_NAME",
           "INDEX_STORAGE", "DATA_DIR", "PROMPTS_STORE_PATH", "CUSTOM_QT_STORE_PATH",
           "INDEX_QT_STORE_PATH", "EXAMPLES_STORE_PATH", "BANK_LABELS_STORE_PATH",
           "SKILLS_STORE_PATH", "CORS_ALLOWED_ORIGINS"):
    os.environ.pop(_k, None)
os.environ["USE_BLOB_INDEXES"] = "false"
os.environ["AGGREGATE_EXTRACT_CONCURRENCY"] = "2"

# The module-level path constants are computed at import. Point the settings
# at a throwaway dir so even import-time defaults never name the repo's
# committed stores; each test then gets its own dirs via the `qs` fixture.
_IMPORT_DIR = Path(tempfile.mkdtemp(prefix="qs-import-"))
atexit.register(shutil.rmtree, _IMPORT_DIR, ignore_errors=True)
os.environ["DOCUMENT_STORE_PATH"] = str(_IMPORT_DIR / "document_store.json")
os.environ["SETTINGS_DIR"] = str(_IMPORT_DIR)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import azure_blob  # noqa: E402
import query_server  # noqa: E402
# ingest_pdfs sets Settings.embed_model at import; import it now so a lazy
# import inside a handler can't later replace the fake embedding.
import utils.create_lab_vectorindex.ingest_pdfs as ingest_pdfs  # noqa: E402

from langchain_core.messages import AIMessage  # noqa: E402
from llama_index.core import Settings  # noqa: E402
from llama_index.core.base.embeddings.base import BaseEmbedding  # noqa: E402
from llama_index.core.llms import MockLLM  # noqa: E402

from tests.pdf_fixtures import make_pdf  # noqa: E402

assert azure_blob.ENABLED is False, "blob sync must be off in tests"


# ── Fakes ─────────────────────────────────────────────────────────────────────

class HashEmbedding(BaseEmbedding):
    """Deterministic bag-of-words embedding. Unlike MockEmbedding (a constant
    vector) it makes retrieval meaningful: a query that shares words with a
    chunk scores higher than one that doesn't."""

    dim: int = 128

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        v[0] = 0.05  # never a zero vector (cosine would divide by zero)
        for tok in re.findall(r"\w+", (text or "").lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)


def default_chat_response(messages) -> str:
    """What FakeChatLLM answers, chosen from the shape of the prompt."""
    system = getattr(messages[0], "content", "") if messages else ""
    human = getattr(messages[-1], "content", "") if messages else ""
    if "Oppfølgingsspørsmål:" in human:                  # skill follow-up rewrite
        return "omskrevet søk om sjokoladefabrikk"
    if "Funn fra " in human and "rapporter:" in human:    # aggregate (free/problems/...)
        return json.dumps({"items": [{
            "label": "Felles tema",
            "description": "Begge dokumentene nevner testtemaet.",
            "sources": ["Rapport om sjokoladefabrikk"],
        }]}, ensure_ascii=False)
    if "Dokumenttittel:" in human:                        # per-document extraction
        return "- Testfunn fra dokumentet\n- Enda et funn"
    if "bibliotekar" in system:                           # derive-metadata
        return json.dumps({"tittel": "Avledet tittel", "publisert_arstall": "2023",
                           "publisert_av": "Testutgiver", "segment": None}, ensure_ascii=False)
    if "ny analysemal" in system:                         # query-type suggest
        return json.dumps({"extract_system": "Finn funn. Svar med punktliste.",
                           "aggregate_system": 'Svar som JSON: {{"items": []}}',
                           "default_question": "Hva finnes?"}, ensure_ascii=False)
    if "Utdrag fra dokumentbanken" in human or "KILDEGRUNNLAG" in system:
        return "Kort svar basert på utdragene [1]."
    if "JSON" in system:
        return json.dumps({"ok": True})
    return "Testsvar."


class FakeChatLLM:
    """Stand-in for the LangChain AzureChatOpenAI models (`_extract_llm`,
    `_aggregate_llm`). Thread-safe enough for the aggregate worker pool:
    each call only appends to a list."""

    def __init__(self, responder=default_chat_response):
        self.responder = responder
        self.calls: list = []

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        return AIMessage(content=self.responder(messages))


# ── 4. Network guard ──────────────────────────────────────────────────────────

_real_connect = socket.socket.connect


def _guarded_connect(self, address, *args, **kwargs):
    host = address[0] if isinstance(address, tuple) else address
    if isinstance(host, str) and host in ("127.0.0.1", "::1", "localhost") or self.family == socket.AF_UNIX:
        return _real_connect(self, address, *args, **kwargs)
    raise RuntimeError(f"Network access blocked in unit tests (tried {address!r}). "
                       "Mark the test with @pytest.mark.azure if it needs Azure.")


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    if request.node.get_closest_marker("azure"):
        yield
        return
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    yield


# ── 3. Per-test isolation ─────────────────────────────────────────────────────

class Paths:
    def __init__(self, root: Path):
        self.root = root
        self.index_storage = root / "index_storage"
        self.data_dir = root / "data"
        self.settings_dir = root / "settings"
        self.document_store = self.settings_dir / "document_store.json"
        self.cwd = root / "cwd"
        for d in (self.index_storage, self.data_dir, self.settings_dir, self.cwd):
            d.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def paths(tmp_path) -> Paths:
    return Paths(tmp_path)


@pytest.fixture
def fake_llm() -> FakeChatLLM:
    return FakeChatLLM()


@pytest.fixture
def qs(paths, monkeypatch, fake_llm):
    """query_server, isolated: tmp paths, fake models, fresh registries."""
    m = query_server
    monkeypatch.chdir(paths.cwd)

    store = str(paths.settings_dir)
    monkeypatch.setattr(m, "INDEX_STORAGE", str(paths.index_storage))
    monkeypatch.setattr(m, "DATA_DIR", str(paths.data_dir))
    monkeypatch.setattr(m, "DOCUMENT_STORE_PATH", str(paths.document_store))
    monkeypatch.setattr(m, "SETTINGS_DIR", store)
    # Same derivation as the module: history lives under INDEX_STORAGE.
    monkeypatch.setattr(m, "USER_HISTORY_DIR", os.path.join(str(paths.index_storage), "_user_history"))
    stores = {
        "PROMPTS_STORE_PATH": "query_type_prompts.json",
        "CUSTOM_QT_STORE_PATH": "custom_query_types.json",
        "INDEX_QT_STORE_PATH": "index_query_types.json",
        "EXAMPLES_STORE_PATH": "example_questions.json",
        "BANK_LABELS_STORE_PATH": "bank_labels.json",
        "SKILLS_STORE_PATH": "skills.json",
    }
    for attr, fname in stores.items():
        monkeypatch.setattr(m, attr, os.path.join(store, fname))
    monkeypatch.setattr(m, "SETTINGS_BLOBS", tuple(
        (fname, os.path.join(store, fname)) for fname in stores.values()))
    monkeypatch.setattr(azure_blob, "ENABLED", False)

    # In-process registries: a fresh object per test.
    monkeypatch.setattr(m, "_indexes", {})
    monkeypatch.setattr(m, "_jobs", {})
    monkeypatch.setattr(m, "_reindex_jobs", {})
    monkeypatch.setattr(m, "_readiness", {
        "state": "loading", "expected": [], "loaded": [], "failed": {},
        "message": m._NOT_READY_MSG,
    })

    # Models.
    monkeypatch.setattr(Settings, "embed_model", HashEmbedding())
    monkeypatch.setattr(Settings, "llm", MockLLM(max_tokens=16))
    monkeypatch.setattr(m, "_extract_llm", fake_llm)
    monkeypatch.setattr(m, "_aggregate_llm", fake_llm)
    return m


@pytest.fixture
def client(qs):
    return qs.app.test_client()


# ── Fixture banks ─────────────────────────────────────────────────────────────

BANK = "testbank"

DOCS = [
    {
        "file": "sjokolade.pdf",
        "tittel": "Rapport om sjokoladefabrikk",
        "publisert_av": "FHI",
        "type_kilde": "Rapport",
        "segment": "Ernæring",
        "lines": ["Rapport om sjokoladefabrikk",
                  "Sjokoladefabrikken produserer kakao og sukker hver dag.",
                  "Barn og unge liker sjokolade, og fabrikken har mange arbeidere."],
    },
    {
        "file": "sykkel.pdf",
        "tittel": "Undersøkelse om sykkelverksted",
        "publisert_av": "NIFU",
        "type_kilde": "Undersøkelse",
        "segment": "Fritid",
        "lines": ["Undersøkelse om sykkelverksted",
                  "Sykkelverkstedet reparerer dekk, kjeder og bremser.",
                  "Ungdom sykler til skolen om sommeren."],
    },
]


def doc_entry(doc: dict, bank: str = BANK) -> dict:
    return {
        "tittel": doc["tittel"],
        "filnavn": f"data/{bank}/{doc['file']}",
        "publisert_arstall": 2024,
        "publisert_av": doc["publisert_av"],
        "type_kilde": doc["type_kilde"],
        "malgruppe": "Barn og unge",
        "antall_deltakere": None,
        "segment": doc["segment"],
        "dokumentkategori": "",
        "oppsummering": "",
        "kilde_url": "",
        "kilde_type": "",
    }


def write_store(paths: Paths, data: dict) -> None:
    paths.document_store.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_store(paths: Paths) -> dict:
    return json.loads(paths.document_store.read_text(encoding="utf-8"))


@pytest.fixture
def seeded_bank(qs, paths):
    """A bank with two PDF entries on disk, listed in document_store.json but
    not built."""
    bank_dir = paths.data_dir / BANK
    bank_dir.mkdir(parents=True, exist_ok=True)
    for d in DOCS:
        (bank_dir / d["file"]).write_bytes(make_pdf(d["lines"]))
    write_store(paths, {BANK: [doc_entry(d) for d in DOCS]})
    return BANK


@pytest.fixture
async def built_bank(qs, paths, seeded_bank):
    """`seeded_bank`, built with the fake embedding and loaded the way the
    server loads at startup (readiness becomes "ready")."""
    ingest_pdfs.run_incremental_ingest(
        storage=qs.INDEX_STORAGE, name=seeded_bank,
        document_store_path=qs.DOCUMENT_STORE_PATH, data_dir=qs.DATA_DIR,
    )
    await qs._load_all_indexes_async()
    assert qs._readiness["state"] == "ready", qs._readiness
    return seeded_bank


async def poll_job(client, url: str, timeout: float = 60.0) -> dict:
    """Poll a job URL (?last=0) until its status leaves "running"."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        resp = await client.get(url)
        assert resp.status_code == 200, await resp.get_data(as_text=True)
        body = await resp.get_json()
        if body["status"] != "running":
            return body
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"job still running after {timeout}s: {body}")
        await asyncio.sleep(0.05)


async def poll_build(client, job_id: str, timeout: float = 60.0) -> dict:
    """Poll a reindex job until the build has *finished*, not just reported
    "done": the status flips to "done" on ingest's own "done" event, before
    the server reloads the index into memory and emits "reload". A caller that
    stops at the status can race the reload (seen against real Azure)."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        body = await poll_job(client, f"/admin/reindex/{job_id}?last=0", timeout=timeout)
        names = {e["event"] for e in body["events"]}
        if body["status"] == "error" or names & {"reload", "reload_failed"}:
            return body
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"build did not reload within {timeout}s: {body}")
        await asyncio.sleep(0.05)
