"""
query_server.py
===============
Quart HTTP server that loads a persisted LlamaIndex VectorStoreIndex
and answers natural-language queries via HTTP.

Supports optional metadata filtering on any document_store field:
    filename, tittel, publisert_av, type_kilde, malgruppe, segment,
    publisert_arstall, antall_deltakere

Run:
    ./.venv/Scripts/python.exe query_server.py

Endpoints:
    GET  /health        → liveness check
    GET  /index/info    → basic stats about the loaded index
    POST /query         → ask a question, get an answer + sources
"""
import asyncio
import base64
import datetime
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Optional
from urllib.parse import quote

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from quart import Quart, request, jsonify, Response, send_file
from quart_cors import cors

from llama_index.core import (
    StorageContext,
    Settings,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    FilterOperator,
    FilterCondition,
)
# Note: SimpleVectorStore does not support nested MetadataFilters, so the whole
# filter tree must stay a flat list of MetadataFilter (multi-value → IN).
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from llama_index.llms.azure_openai import AzureOpenAI
from langchain_openai import AzureChatOpenAI
import aggregate_workflow
from aggregate_workflow import aggregate_graph, QUERY_TYPES, _spec_fields
import azure_blob
import json_store
import net_guard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
# The Azure SDK logs every HTTP request at INFO. With Application Insights on,
# the exporter's own requests and failures were logged, picked up as telemetry,
# exported and logged again — one round a second. Keep the exporter's messages
# on the console only, and drop the per-request lines.
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
_ai_exporter_log = logging.getLogger("azure.monitor.opentelemetry.exporter")
_ai_exporter_log.propagate = False
_ai_exporter_log.addHandler(logging.StreamHandler())

# ── Environment detection ─────────────────────────────────────────────────────

def RunningLocally():
    if 'WEBSITE_SITE_NAME' in os.environ or 'FUNCTIONS_WORKER_RUNTIME' in os.environ:
        return False
    else:
        print("Logging info locally")
        return True

_LOCAL = RunningLocally()

# ── Config ────────────────────────────────────────────────────────────────────

def _path_setting(env_var: str, default: str) -> str:
    """A path from the environment, used exactly as given (absolute or
    relative). Only the built-in default is made relative to the working
    directory when running locally ("/data" → "./data"); prefixing "." to a
    configured value turned "/mnt/x" into "./mnt/x" and "C:\\x" into ".C:\\x"."""
    value = os.getenv(env_var)
    if value:
        return value
    return ("." + default) if _LOCAL else default


INDEX_STORAGE     = _path_setting("INDEX_STORAGE", "/blobstorage/chatbot")
DATA_DIR          = _path_setting("DATA_DIR", "/data")
SIMILARITY_TOP_K  = int(os.getenv("SIMILARITY_TOP_K",   "5"))
SIMILARITY_CUTOFF = float(os.getenv("SIMILARITY_CUTOFF", "0.3"))

# ── Security limits ───────────────────────────────────────────────────────────
# Cap request bodies (uploads) and server-side URL fetches so a single request
# can't exhaust memory/disk. Tunable via env for unusually large documents.
MAX_UPLOAD_BYTES      = int(os.getenv("MAX_UPLOAD_BYTES",      str(100 * 1024 * 1024)))  # 100 MB
FETCH_URL_MAX_BYTES   = int(os.getenv("FETCH_URL_MAX_BYTES",   str(100 * 1024 * 1024)))  # 100 MB
# Document types the ingest pipeline can actually read; anything else is rejected
# at upload time rather than stored and failing silently later.
ALLOWED_UPLOAD_EXTS   = {".pdf", ".pptx", ".ppt", ".docx"}

# Browser origins allowed to call this API (CORS). Defaults to the two deployed
# clients; override with a comma-separated CORS_ALLOWED_ORIGINS (e.g. to add a
# local dev origin such as http://localhost:5173). Exact match — no trailing slash.
_DEFAULT_CORS_ORIGINS = (
    "https://witty-beach-06ba13e03.7.azurestaticapps.net,"
    "https://black-grass-09a92f203.7.azurestaticapps.net"
)
CORS_ALLOWED_ORIGINS = [
    o.strip().rstrip("/")
    for o in os.getenv("CORS_ALLOWED_ORIGINS", _DEFAULT_CORS_ORIGINS).split(",")
    if o.strip()
]
# In local dev the SPA runs on a localhost origin (e.g. Vite on :5173) and calls
# this server cross-origin, so allow any localhost/127.0.0.1 port there. Never
# added in Azure — production stays limited to the deployed clients above.
if _LOCAL:
    CORS_ALLOWED_ORIGINS = CORS_ALLOWED_ORIGINS + [
        re.compile(r"^http://(localhost|127\.0\.0\.1)(:\d+)?$")
    ]

# Fallback document store used when an index has no local document_store.json
_doc_store_env = os.getenv("DOCUMENT_STORE_PATH")
DOCUMENT_STORE_PATH = _doc_store_env or "./utils/create_lab_vectorindex/document_store.json"

# Where a settings store lives unless its own *_STORE_PATH says otherwise. In
# Azure the app folder is wiped on every restart and deploy; only the mounted
# share survives, so a store without its own app setting goes next to
# document_store.json there. Locally it stays in the repo folder.
_LOCAL_SETTINGS_DIR = "./utils/create_lab_vectorindex"
SETTINGS_DIR = os.getenv("SETTINGS_DIR") or (
    _LOCAL_SETTINGS_DIR if _LOCAL or not _doc_store_env else os.path.dirname(_doc_store_env)
)


# Path settings that must be set in Azure (README, "Stier — må settes"):
# without them the app writes to the app folder or /tmp and loses state on the
# next restart or deploy.
REQUIRED_AZURE_PATH_VARS = ("DOCUMENT_STORE_PATH", "INDEX_STORAGE", "DATA_DIR")


def _config_warnings(env=os.environ, local: bool = _LOCAL) -> list[str]:
    """Problems with the path configuration, for the startup log and /health."""
    if local:
        return []
    warnings = [f"{var} er ikke satt: data lagres på et sted som ikke overlever omstart."
                for var in REQUIRED_AZURE_PATH_VARS if not env.get(var)]
    if not env.get("SETTINGS_DIR") and not env.get("DOCUMENT_STORE_PATH"):
        warnings.append("SETTINGS_DIR er ikke satt (og heller ikke DOCUMENT_STORE_PATH): "
                        "innstillingsfiler uten egen *_STORE_PATH lagres i app-mappa.")
    return warnings


CONFIG_WARNINGS = _config_warnings()
for _w in CONFIG_WARNINGS:
    logging.error("[config] KONFIGURASJONSFEIL: %s", _w)


def _settings_path(env_var: str, filename: str) -> str:
    return os.getenv(env_var) or os.path.join(SETTINGS_DIR, filename)


# Editable per-query-type prompt overrides (persisted + mirrored to blob).
PROMPTS_STORE_PATH = _settings_path("PROMPTS_STORE_PATH", "query_type_prompts.json")
PROMPTS_BLOB_NAME = "query_type_prompts.json"
CUSTOM_QT_STORE_PATH = _settings_path("CUSTOM_QT_STORE_PATH", "custom_query_types.json")
CUSTOM_QT_BLOB_NAME = "custom_query_types.json"
EDITABLE_PROMPT_FIELDS = ("extract_system", "extract_prompt", "aggregate_system", "aggregate_prompt")

# Per-index list of enabled analysetyper (query types). Maps {index_name: [keys]}.
# An index without an entry falls back to the client's built-in defaults.
INDEX_QT_STORE_PATH = _settings_path("INDEX_QT_STORE_PATH", "index_query_types.json")
INDEX_QT_BLOB_NAME = "index_query_types.json"
EXAMPLES_STORE_PATH = _settings_path("EXAMPLES_STORE_PATH", "example_questions.json")
EXAMPLES_BLOB_NAME = "example_questions.json"
# Display names for the banks, {index_name: label}. The key itself stays: it is
# the folder name on disk and in blob, and part of every stored file path.
BANK_LABELS_STORE_PATH = _settings_path("BANK_LABELS_STORE_PATH", "bank_labels.json")
BANK_LABELS_BLOB_NAME = "bank_labels.json"
# Skills: a prompt that answers a question from one search across the whole
# bank, {key: {label, description, prompt, top_k, banks}}. The analysemaler
# read every document; a skill reads the passages most like the question.
SKILLS_STORE_PATH = _settings_path("SKILLS_STORE_PATH", "skills.json")
SKILLS_BLOB_NAME = "skills.json"

# Every store above that is written at runtime and mirrored to blob. Restored
# on startup — add new stores here, or a deploy will revert them.
SETTINGS_BLOBS = (
    (PROMPTS_BLOB_NAME,   PROMPTS_STORE_PATH),
    (CUSTOM_QT_BLOB_NAME, CUSTOM_QT_STORE_PATH),
    (INDEX_QT_BLOB_NAME,  INDEX_QT_STORE_PATH),
    (EXAMPLES_BLOB_NAME,  EXAMPLES_STORE_PATH),
    (BANK_LABELS_BLOB_NAME, BANK_LABELS_STORE_PATH),
    (SKILLS_BLOB_NAME,    SKILLS_STORE_PATH),
)

print(f"[config] LOCAL={_LOCAL}", flush=True)
print(f"[config] INDEX_STORAGE={INDEX_STORAGE}", flush=True)
print(f"[config] DATA_DIR={DATA_DIR}", flush=True)
print(f"[config] DOCUMENT_STORE_PATH (fallback)={DOCUMENT_STORE_PATH}", flush=True)
for _blob_name, _path in SETTINGS_BLOBS:
    print(f"[config] settings {_blob_name} -> {_path}", flush=True)
print(f"[config] BLOB_SYNC: enabled={azure_blob.ENABLED}  in_azure={azure_blob.IN_AZURE}  container={azure_blob.CONTAINER_NAME!r}", flush=True)

# All metadata fields that can be filtered on
FILTERABLE_FIELDS = {
    "tittel",
    "segment",
    "dokumentkategori",
    "antall_deltakere",
    "malgruppe",
    "publisert_av",
    "type_kilde",
}

# ── LlamaIndex models ─────────────────────────────────────────────────────────

Settings.embed_model = AzureOpenAIEmbedding(
    model=os.getenv("AZURE_OPENAI_EMBEDDINGS_MODEL"),
    deployment_name=os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT"),
    api_key=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_EMBEDDINGS_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_VERSION"),
)

Settings.llm = AzureOpenAI(
    model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    temperature=0.0,
)

Settings.text_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=128)

# Deployments that only accept the default temperature and answer 400 to
# temperature=0.0 (the GPT-6 series and the o-series). Matched on the
# deployment name; override with AZURE_OPENAI_NO_TEMPERATURE_PATTERN.
_NO_TEMPERATURE = re.compile(os.getenv("AZURE_OPENAI_NO_TEMPERATURE_PATTERN", r"^(gpt-6|o\d)"), re.I)


def _chat_llm(deployment: Optional[str]) -> AzureChatOpenAI:
    kwargs = {} if _NO_TEMPERATURE.search(deployment or "") else {"temperature": 0.0}
    return AzureChatOpenAI(
        azure_deployment=deployment,
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        timeout=120,
        **kwargs,
    )


# Strong model for skills and per-document extraction.
_extract_llm = _chat_llm(os.getenv("AZURE_OPENAI_EXTRACT_DEPLOYMENT"))

# Model for the final cross-document aggregation.
_aggregate_llm = _chat_llm(os.getenv("AZURE_OPENAI_AGGREGATE_DEPLOYMENT"))

# ── App setup ─────────────────────────────────────────────────────────────────

app = Quart(__name__)
# Content-Disposition is exposed so the client can read the file name of a
# report download (cross-origin responses hide it otherwise).
app = cors(app, allow_origin=CORS_ALLOWED_ORIGINS, expose_headers=["Content-Disposition"])
# Reject oversized request bodies before they're buffered (uploads, JSON).
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# name -> {"index": VectorStoreIndex, "doc_store_path": str}
_indexes: dict[str, dict] = {}

# ── Index load readiness ──────────────────────────────────────────────────────
# Clients poll /health and must wait until state == "ready" before querying.
# We never silently fall back to a different index when the requested one is
# missing — that would answer from the wrong dataset.
_NOT_READY_MSG = "Serveren laster fortsatt indekser. Prøv igjen om noen sekunder."
_readiness: dict = {
    "state":    "loading",   # "loading" | "ready" | "error"
    "expected": [],           # index names we attempt to load (have on-disk data)
    "loaded":   [],           # names successfully loaded into memory
    "failed":   {},           # name -> error string
    "message":  _NOT_READY_MSG,
}


def _set_ready_state() -> None:
    """Recompute the overall readiness from expected/loaded/failed.

    Ready means: every expected index loaded and at least one index is available.
    """
    expected = _readiness["expected"]
    loaded   = list(_indexes)
    _readiness["loaded"] = loaded
    if not expected:
        _readiness["state"] = "error"
        _readiness["message"] = "Ingen indekser funnet å laste."
    elif _readiness["failed"]:
        _readiness["state"] = "error"
        failed = ", ".join(sorted(_readiness["failed"]))
        _readiness["message"] = f"Klarte ikke å laste indeks(er): {failed}"
    elif all(n in _indexes for n in expected):
        _readiness["state"] = "ready"
        _readiness["message"] = ""
    else:
        _readiness["state"] = "loading"
        _readiness["message"] = _NOT_READY_MSG


def _not_ready_response():
    """503 the browser can read — work endpoints reject until indexes are ready."""
    return jsonify({
        "error":    "server_not_ready",
        "ready":    False,
        "status":   _readiness["state"],
        "message":  _readiness["message"],
        "expected": _readiness["expected"],
        "loaded":   _readiness["loaded"],
        "failed":   _readiness["failed"],
    }), 503


def _read_doc_store_entries(doc_store_path: str, index_name: str) -> list[dict]:
    """Load entries for a given index from document_store.json.
    Supports legacy flat-list format and new dict-of-lists format:
      {"IndexName": [...], "OtherIndex": [...]}
    """
    with open(doc_store_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    # Never another bank's entries: a bank missing from the store has none.
    entries = data.get(index_name) if index_name else None
    return entries if isinstance(entries, list) else []

# ── Job store for async aggregate jobs ───────────────────────────────────────
# job_id -> {"status": "running"|"done"|"error", "events": [...], "result": {...},
#            "done_at": <monotonic seconds when it reached a terminal status>}
_jobs: dict = {}

# A finished analysis is kept so both report variants (.docx/.pdf) can be
# downloaded, but not forever — drop terminal jobs older than this so results
# don't pile up in memory for a long-running process. Tunable via env.
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "3600"))

# Damage limits while the API has no authentication: how many analyses and
# builds may run at once. Each analysis fans out to its own extraction pool,
# so it runs on a dedicated executor and can't starve the shared default
# executor that /query, /skill/query and the file endpoints use.
MAX_CONCURRENT_ANALYSES = max(1, int(os.getenv("MAX_CONCURRENT_ANALYSES", "3")))
MAX_CONCURRENT_BUILDS = max(1, int(os.getenv("MAX_CONCURRENT_BUILDS", "2")))
_analysis_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_ANALYSES,
                                        thread_name_prefix="analysis")
_build_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_BUILDS,
                                     thread_name_prefix="build")


def _too_busy(what: str):
    return jsonify({"error": f"For mange {what} kjører akkurat nå. Prøv igjen om litt.",
                    "code": "too_many_jobs"}), 429


def _purge_old_jobs() -> None:
    """Remove finished jobs whose results have outlived JOB_TTL_SECONDS. Running
    jobs (no done_at yet) are always kept. Call when a new job is created."""
    now = time.monotonic()
    for jid, job in list(_jobs.items()):
        done_at = job.get("done_at")
        if done_at is not None and now - done_at > JOB_TTL_SECONDS:
            _jobs.pop(jid, None)


def _text_fingerprint(text) -> str:
    """For logs: the length and a short hash of a user's question, never the
    text itself (it may contain personal data and ends up in App Insights)."""
    t = text if isinstance(text, str) else ""
    return f"len={len(t)} sha256={hashlib.sha256(t.encode('utf-8')).hexdigest()[:12]}"


def _resolve_index(name: Optional[str]):
    """Return (index_name, entry) for the requested name.

    Strict: when a specific name is requested but not loaded, returns
    (name, None) instead of silently substituting another index — the caller
    turns that into an error. Only when no name is requested do we default to
    the first loaded index.
    """
    print(f"[_resolve_index] requested name: {name}, available indexes: {list(_indexes)}", flush=True)
    if name:
        if name in _indexes:
            print(f"[_resolve_index] resolved to index: {name}", flush=True)
            return name, _indexes[name]
        print(f"[_resolve_index] requested index '{name}' not loaded — no fallback", flush=True)
        return name, None
    first = next(iter(_indexes), None)
    print(f"[_resolve_index] no index requested → default to first: {first}", flush=True)
    return first, _indexes.get(first)


def _index_or_error(requested: Optional[str]):
    """Resolve an index while enforcing load readiness.

    Returns (index_name, entry, error) where `error` is a ready-to-return
    response tuple (or None). While indexes are still loading we 503 so the
    client waits; once loading is done we never substitute a different index.
    """
    if _readiness["state"] == "loading":
        return None, None, _not_ready_response()
    index_name, entry = _resolve_index(requested)
    if entry is None:
        if requested:
            return requested, None, (jsonify({
                "error":   "index_not_loaded",
                "ready":   False,
                "status":  _readiness["state"],
                "message": _readiness["message"] or f"Indeksen '{requested}' er ikke tilgjengelig.",
                "loaded":  list(_indexes),
                "failed":  _readiness["failed"],
            }), 503)
        return None, None, (jsonify({
            "error":   "no_indexes_loaded",
            "ready":   False,
            "status":  _readiness["state"],
            "message": _readiness["message"] or "Ingen indekser lastet inn.",
            "loaded":  list(_indexes),
        }), 503)
    return index_name, entry, None


async def _load_all_indexes_async():
    global _indexes

    # Pull canonical copy from Azure Blob container before loading from disk
    # (no-op when not in Azure or when CONNECTION_STRING isn't configured).
    if azure_blob.ENABLED:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            azure_blob.bootstrap_download,
            INDEX_STORAGE, DATA_DIR, DOCUMENT_STORE_PATH,
        )
        # Settings edited at runtime. A deploy overwrites these files with the
        # committed copies, so blob is the canonical source and must win. A blob
        # that doesn't exist yet leaves the local file alone (best-effort).
        for blob_name, local_path in SETTINGS_BLOBS:
            await loop.run_in_executor(
                None, azure_blob.download_file, blob_name, local_path,
            )

    if not os.path.isdir(INDEX_STORAGE):
        print(f"[index] INDEX_STORAGE not found: {INDEX_STORAGE}", flush=True)
        _readiness["expected"] = []
        _set_ready_state()
        return
    print(f"[index] Loading indexes from {INDEX_STORAGE} ...", flush=True)

    # Derive the list of index names from document_store.json keys only
    if os.path.isfile(DOCUMENT_STORE_PATH):
        with open(DOCUMENT_STORE_PATH, "r", encoding="utf-8") as _f:
            _ds = json.load(_f)
        names = sorted(_ds.keys()) if isinstance(_ds, dict) else []
    else:
        names = []

    print(f"[index] Found index names in document_store.json: {names}", flush=True)

    # Filter to those that actually have a built index on disk
    names = [n for n in names if os.path.isfile(os.path.join(INDEX_STORAGE, n, "docstore.json"))]

    print(f"[index] Indexes with on-disk data: {names}", flush=True)

    # Record which indexes we expect to load so readiness can require them all.
    _readiness["expected"] = list(names)
    _readiness["failed"] = {}

    if not names:
        print(f"[index] No matching indexes found in {DOCUMENT_STORE_PATH} / {INDEX_STORAGE}", flush=True)
        _set_ready_state()
        return

    loop = asyncio.get_event_loop()
    for name in names:
        persist_dir = os.path.join(INDEX_STORAGE, name)
        local_store = os.path.join(persist_dir, "document_store.json")
        doc_store_path = local_store if os.path.isfile(local_store) else DOCUMENT_STORE_PATH

        def _load(d=persist_dir, n=name, p=doc_store_path):
            print(f"[index] Loading '{n}' from {d} ...", flush=True)
            ctx = StorageContext.from_defaults(persist_dir=d)
            idx = load_index_from_storage(ctx)
            # Labels edited since the last build live in the list, not in the
            # index files — apply them before anything queries this.
            _refresh_loaded_index(n, idx, p)
            print(f"[index] '{n}' ready.", flush=True)
            return idx

        try:
            idx = await loop.run_in_executor(None, _load)
            _indexes[name] = {"index": idx, "doc_store_path": doc_store_path}
            _readiness["failed"].pop(name, None)
        except Exception as e:
            logging.error("[index] FAILED to load '%s': %s", name, e, exc_info=True)
            _readiness["failed"][name] = "Kunne ikke laste indeksen."
        # Update readiness incrementally so /health reflects progress.
        _set_ready_state()

    _set_ready_state()
    print(f"[index] Loaded {len(_indexes)} index(es): {list(_indexes)} — state={_readiness['state']}", flush=True)


async def _load_all_indexes_guarded():
    """Run the loader and ensure readiness never gets stuck on "loading"."""
    try:
        await _load_all_indexes_async()
    except Exception as e:
        logging.error("Index loading crashed: %s", e, exc_info=True)
        _readiness["state"] = "error"
        _readiness["message"] = "Indekslasting feilet."


@app.before_serving
async def _spawn_loader_after_bind():
    loop = asyncio.get_event_loop()
    loop.create_task(_load_all_indexes_guarded())
    print("[server] Server is live. Indexes loading in background...", flush=True)


# ── Filter builder ────────────────────────────────────────────────────────────

def _build_filters(filter_dict: dict) -> Optional[MetadataFilters]:
    """
    Build a flat LlamaIndex MetadataFilters.

    SimpleVectorStore does not support nested MetadataFilters, so every field
    becomes a single MetadataFilter:
    - Single value per field         → EQ filter
    - Multiple values (';'-joined)   → IN filter (field value is one of these)
    - Multiple fields                → AND across fields
    """
    if not filter_dict:
        return None

    and_conditions = []

    for key, value in filter_dict.items():
        if key not in FILTERABLE_FIELDS:
            logging.warning("Ignoring unknown filter field: %s", key)
            continue
        values = [v.strip() for v in str(value).split(";") if v.strip()]
        if not values:
            continue
        if len(values) == 1:
            and_conditions.append(
                MetadataFilter(key=key, value=values[0], operator=FilterOperator.EQ)
            )
        else:
            # "value is one of these" — a flat IN filter, not a nested OR group.
            and_conditions.append(
                MetadataFilter(key=key, value=values, operator=FilterOperator.IN)
            )

    if not and_conditions:
        return None

    return MetadataFilters(filters=and_conditions, condition=FilterCondition.AND)


def _active_filenames(index_name: str) -> Optional[list[str]]:
    """Return the list of filenames currently in document_store.json for an index.
    Returns None if the index isn't tracked in JSON at all (no restriction applied);
    returns [] if the index is tracked but has no entries (block all chunks)."""
    try:
        with open(DOCUMENT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or index_name not in data:
        return None
    entries = data.get(index_name, [])
    valid = []
    for e in entries:
        if e.get("url"):
            valid.append(e["url"])
        elif e.get("filnavn"):
            valid.append(os.path.basename(e["filnavn"].replace("\\", os.sep)))
    return valid


def _combine_and(*items) -> Optional[MetadataFilters]:
    """AND-combine MetadataFilter / MetadataFilters / None items into a single
    *flat* MetadataFilters. SimpleVectorStore rejects nested MetadataFilters, so
    any AND sub-group is spliced into one flat filter list rather than nested."""
    flat: list[MetadataFilter] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, MetadataFilters) and item.condition == FilterCondition.AND:
            flat.extend(item.filters)
        else:
            flat.append(item)
    if not flat:
        return None
    return MetadataFilters(filters=flat, condition=FilterCondition.AND)


# ── Deep links into web sources ───────────────────────────────────────────────
# Make citations point straight at the cited material:
#   - web PDF (has a page number) → <url>#page=N  (browser PDF viewer)
#   - web HTML page (no page)     → <url>#:~:text=…  (W3C Text Fragment;
#       Chrome/Edge & Safari 16.1+ scroll to and highlight the passage,
#       other browsers just open the page top)
_SPA_FRAGMENT_MARKER = "/temabeskrivelse/"


def _looks_like_web_url(s: Optional[str]) -> bool:
    return isinstance(s, str) and s.strip().lower().startswith(("http://", "https://"))


def _source_deep_link(base_url: Optional[str], excerpt: Optional[str], page=None) -> str:
    """Build a deep link to the cited material on a web source.

    Returns "" when not applicable (non-web URL, SPA topic page whose text is
    rendered from JSON, or too little text to match reliably).
    """
    base = (base_url or "").strip()
    if not _looks_like_web_url(base):
        return ""

    # A numeric page means this URL serves a PDF — link to the page directly.
    # (PDF labels can be non-numeric like 'iv'; those fall through.)
    try:
        page_num = int(str(page).strip()) if page not in (None, "") else None
    except (TypeError, ValueError):
        page_num = None
    if page_num is not None:
        return f"{base.split('#', 1)[0]}#page={page_num}"

    if _SPA_FRAGMENT_MARKER in base:
        return ""

    # The chunk text carries newlines where the page has block boundaries
    # (paragraphs, list items, headings). A Text Fragment anchor term cannot
    # span a block boundary, so we anchor *within a single block*: pick the
    # longest line (the most substantial paragraph) and build the anchors there.
    blocks = [re.sub(r"\s+", " ", ln).strip() for ln in (excerpt or "").splitlines()]
    blocks = [b for b in blocks if len(b) >= 20]
    if not blocks:
        whole = re.sub(r"\s+", " ", (excerpt or "")).strip()
        if len(whole) < 12:
            return ""
        blocks = [whole]

    target = max(blocks, key=len)
    words = target.split(" ")
    # Excerpts are often truncated mid-word — a partial trailing word would never
    # match the live page and break the whole highlight, so drop it.
    if len(words) > 3:
        words = words[:-1]

    enc = lambda s: quote(s, safe="")
    if len(words) > 14:
        # Range match (textStart,textEnd) within one block → highlights the
        # whole paragraph between the two anchors.
        directive = "text=" + enc(" ".join(words[:8])) + "," + enc(" ".join(words[-6:]))
    else:
        # Short paragraph: highlight it as one contiguous phrase.
        directive = "text=" + enc(" ".join(words))
    # Append the fragment directive after any existing #fragment.
    return f"{base}:~:{directive}" if "#" in base else f"{base}#:~:{directive}"


def _citation_link(web_url, kilde_url, kilde_type, page, excerpt) -> str:
    """Best deep link for a citation, pointing at the original source.

    - URL-ingested web source       → page→#page else text fragment
    - materialized PDF (kilde_type)  → kilde_url#page=N (PDF page maps 1:1)
    - materialized HTML (kilde_type) → text fragment on the original page
      (the stored PDF's page number doesn't map to the web page)
    """
    if web_url:
        return _source_deep_link(web_url, excerpt, page)
    if kilde_url and kilde_type == "pdf":
        return _source_deep_link(kilde_url, excerpt, page)
    if kilde_url and kilde_type == "html":
        return _source_deep_link(kilde_url, excerpt, None)
    return ""


# ── Document store endpoint ──────────────────────────────────────────────────

def _unique_sorted(entries, field):
    """Return sorted unique non-empty values for a field, splitting on ';'."""
    vals = set()
    for e in entries:
        raw = str(e.get(field) or "").strip()
        for part in raw.split(";"):
            part = part.strip()
            if part:
                vals.add(part)
    return sorted(vals)

@app.get("/document-store/filter-options")
async def document_store_filter_options():
    """
    Returns unique dropdown options derived from the index's document_store.json.
    Pass ?index_name=<name> to target a specific index.
    Uses the requested name as-is — does NOT fall back to another loaded index,
    which would silently mix in entries from a different dataset.
    """
    req_index = (request.args.get("index_name") or "").strip()
    # Prefer the per-index doc_store_path when the index is loaded, otherwise the global one.
    entry = _indexes.get(req_index) if req_index else None
    doc_store_path = entry["doc_store_path"] if entry else DOCUMENT_STORE_PATH
    print(f"[/document-store/filter-options] index={req_index!r} doc_store_path={doc_store_path}", flush=True)

    if not os.path.isfile(doc_store_path):
        logging.error("filter-options: document store missing at %s", doc_store_path)
        return jsonify({"error": "Fant ikke dokumentlisten."}), 404

    def _read_strict():
        with open(doc_store_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data  # legacy flat list — return as-is
        if not req_index:
            # No index requested — flatten everything
            all_entries = []
            for v in data.values():
                if isinstance(v, list):
                    all_entries.extend(v)
            return all_entries
        # Strict: return only the entries listed under this index, or empty.
        return list(data.get(req_index, []))

    loop = asyncio.get_event_loop()
    try:
        entries = await loop.run_in_executor(None, _read_strict)
    except Exception as e:
        logging.error("filter-options: could not read %s: %s", doc_store_path, e, exc_info=True)
        return jsonify({"error": "Kunne ikke lese dokumentlisten."}), 500

    result = {}
    for key in sorted(FILTERABLE_FIELDS):
        vals = _unique_sorted(entries, key)
        if vals:
            result[key] = vals

    skip_keys = {"text", "excerpt", "chunk_id", "file_path", "doc_id", "page_label"}
    result["_entries"] = [
        {k: v for k, v in e.items() if k not in skip_keys}
        for e in entries
    ]
    return jsonify(result)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Readiness probe. Always 200 — the body's `ready` flag tells the client
    whether all indexes finished loading. Work endpoints still 503 until ready."""
    return jsonify({
        "status":         _readiness["state"],
        "ready":          _readiness["state"] == "ready",
        "message":        _readiness["message"],
        "expected":       _readiness["expected"],
        "loaded":         _readiness["loaded"],
        "failed":         _readiness["failed"],
        "indexes_loaded": list(_indexes),  # back-compat
        # Missing path settings in Azure (empty when the config is sound).
        "config_warnings": CONFIG_WARNINGS,
    })


@app.get("/indexes")
async def list_indexes():
    if not os.path.isfile(DOCUMENT_STORE_PATH):
        return jsonify([])
    def _load():
        with open(DOCUMENT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sorted(data.keys()) if isinstance(data, dict) else []
    loop = asyncio.get_event_loop()
    try:
        return jsonify(await loop.run_in_executor(None, _load))
    except Exception:
        return jsonify([])


# ── Per-user conversation history ─────────────────────────────────────────────
# Identity comes from App Service Authentication ("Easy Auth"): the signed-in
# Entra ID user's UPN is injected as the X-MS-CLIENT-PRINCIPAL-NAME header.
# Stored as one JSON file per user on the (durable) index file share so the
# conversation log follows the user across devices/browsers. When auth is off
# (or local dev) there's no identity → the client keeps its per-browser log.
USER_HISTORY_DIR = os.path.join(INDEX_STORAGE, "_user_history")
HISTORY_MAX_SERVER = 50


def _current_user() -> Optional[str]:
    """Return the signed-in user's identifier, or None when unauthenticated."""
    name = (request.headers.get("X-MS-CLIENT-PRINCIPAL-NAME") or "").strip()
    if not name:
        raw = request.headers.get("X-MS-CLIENT-PRINCIPAL")
        if raw:
            try:
                claims = json.loads(base64.b64decode(raw)).get("claims", [])
                for c in claims:
                    if c.get("typ") in ("preferred_username", "emails",
                                        "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress"):
                        name = (c.get("val") or "").strip()
                        if name:
                            break
            except Exception:
                name = ""
    return name or None


def _user_history_path(user: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.@-]", "_", user) or "_anonymous"
    return os.path.join(USER_HISTORY_DIR, f"{safe}.json")


@app.get("/me")
async def whoami():
    return jsonify({"user": _current_user()})


@app.get("/history")
async def get_history():
    user = _current_user()
    if not user:
        return jsonify({"history": [], "user": None})
    try:
        data = await asyncio.to_thread(json_store.read_json, _user_history_path(user))
        if isinstance(data, list):
            return jsonify({"history": data, "user": user})
    except Exception:
        logging.warning("Could not read history for %s", user, exc_info=True)
    return jsonify({"history": [], "user": user})


@app.put("/history")
async def put_history():
    user = _current_user()
    if not user:
        # No identity → nothing to persist server-side; client keeps it locally.
        return jsonify({"ok": False, "user": None, "stored": False})
    body = await request.get_json(force=True, silent=True)
    items = body.get("history") if isinstance(body, dict) else body
    if not isinstance(items, list):
        return jsonify({"error": "Expected a JSON list or {history: [...]}"}), 400
    items = items[:HISTORY_MAX_SERVER]
    try:
        await asyncio.to_thread(json_store.write_json, _user_history_path(user), items, indent=None)
    except Exception as e:
        logging.error("Could not write history for %s: %s", user, e, exc_info=True)
        return jsonify({"error": "Could not persist history"}), 500
    return jsonify({"ok": True, "user": user, "stored": True, "count": len(items)})


@app.get("/query-types")
async def query_types():
    return jsonify(_effective_query_types())


@app.get("/index/info")
async def index_info():
    if not _indexes:
        return jsonify({"error": "No indexes loaded yet"}), 503
    result = {}
    for name, entry in _indexes.items():
        try:
            doc_count = len(entry["index"].docstore.docs)
        except Exception:
            doc_count = -1
        result[name] = {"document_chunks": doc_count}
    return jsonify({
        "indexes":           result,
        "filterable_fields": sorted(FILTERABLE_FIELDS),
    })


@app.post("/query")
async def query():
    """
    POST /query
    Body (JSON):
        {
            "question": "Hva sier rapporten om skolefravær?",
            "top_k":    5,          // optional
            "cutoff":   0.3,        // optional
            "filters":  {           // optional — all combined with AND
                "filename":          "NIFUrapport2023-14.pdf",
                "segment":           "Skolefravær",
                "publisert_av":      "NIFU",
                "publisert_arstall": 2023,
                "type_kilde":        "Rapport",
                "malgruppe":         "Barn og unge"
            }
        }
    """
    body = await request.get_json(force=True)
    body = body if isinstance(body, dict) else {}
    logging.info("[/query] question %s index=%r", _text_fingerprint(body.get("question")), body.get("index_name"))

    index_name, entry, err = _index_or_error(body.get("index_name"))
    if err:
        return err

    question = body.get("question", "").strip()
    if not question:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    try:
        top_k  = _num_param(body.get("top_k"), "top_k", SIMILARITY_TOP_K, 1, MAX_QUERY_TOP_K)
        cutoff = _num_param(body.get("cutoff"), "cutoff", SIMILARITY_CUTOFF, 0.0, 1.0, cast=float)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    user_filters = _build_filters(body.get("filters") or {})

    # Restrict to filenames currently in document_store.json — keeps /query
    # consistent with /aggregate (which already iterates JSON entries).
    active = _active_filenames(index_name)
    active_filter = None
    if active is not None:
        if not active:
            return jsonify({
                "question": question,
                "filters":  body.get("filters") or {},
                "answer":   "Ingen aktive dokumenter i indeksen.",
                "sources":  [],
            })
        active_filter = MetadataFilter(key="filename", value=active, operator=FilterOperator.IN)

    filters = _combine_and(user_filters, active_filter)
    print(f"[/query] index={index_name} active_count={len(active) if active is not None else 'unfiltered'} filters={filters}", flush=True)

    # ── Retrieve + synthesize in executor (LlamaIndex is sync) ───────────────
    def _run_query():
        from llama_index.core.response_synthesizers import get_response_synthesizer

        retriever = entry["index"].as_retriever(
            similarity_top_k=top_k,
            similarity_cutoff=cutoff,
            filters=filters,
        )
        nodes_with_scores = retriever.retrieve(question)
        print(f"[_run_query] retrieved {len(nodes_with_scores)} nodes, filters={filters}", flush=True)

        # Synthesize answer from the filtered nodes directly
        synthesizer = get_response_synthesizer()
        response = synthesizer.synthesize(question, nodes=nodes_with_scores)

        return str(response), nodes_with_scores

    loop = asyncio.get_event_loop()
    try:
        answer, nodes_with_scores = await loop.run_in_executor(None, _run_query)
    except Exception as e:
        logging.error("Query failed: %s", e, exc_info=True)
        return jsonify({"error": "Query failed"}), 500

    # ── Build sources ─────────────────────────────────────────────────────────
    sources = []
    seen: set[str] = set()

    for nws in nodes_with_scores:
        node     = getattr(nws, "node", nws)
        meta     = getattr(node, "metadata", {}) or {}
        text     = (getattr(node, "text", None) or "").strip()
        chunk_id = getattr(node, "id_", "") or getattr(node, "node_id", "")

        if chunk_id in seen:
            continue
        seen.add(chunk_id)

        sources.append({
            "filename":         meta.get("filename", "unknown"),
            "tittel":           meta.get("tittel", ""),
            "publisert_av":     meta.get("publisert_av", ""),
            "publisert_arstall":meta.get("publisert_arstall"),
            "type_kilde":       meta.get("type_kilde", ""),
            "malgruppe":        meta.get("malgruppe", ""),
            "segment":          meta.get("segment", ""),
            "dokumentkategori": meta.get("dokumentkategori", ""),
            "kilde_url":        meta.get("kilde_url", ""),
            "page_number":      meta.get("page_label") or meta.get("page"),
            "score":            round(float(getattr(nws, "score", 0.0)), 4),
            "excerpt":          text[:300],
            # Deep link to the cited material in the original source.
            "deep_link":        _citation_link(
                meta.get("url"), meta.get("kilde_url"), meta.get("kilde_type"),
                meta.get("page_label") or meta.get("page"), text),
        })

    return jsonify({
        "question": question,
        "filters":  body.get("filters") or {},
        "answer":   answer,
        "sources":  sources,
    })


@app.post("/skill/query")
async def skill_query():
    """Answer a question with a skill: one search across the bank, then the
    skill's prompt over the passages found.

    A skill marked `dialog` may also ask the user back instead of answering.

    Body: {skill, question, index_name, filters?, language?, history?}. The
    passages are numbered in the prompt and returned in that order as `sources`,
    so an answer's [n] points at sources[n-1].

    `history` ([{question, answer}], oldest first) makes it a conversation: the
    server keeps no session — the client sends the earlier turns. A follow-up is
    then rewritten into a standalone search before retrieval, and the earlier
    turns go to the model as context."""
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    from aggregate_workflow import LANGUAGES, DEFAULT_LANGUAGE, _doc_link

    body = await request.get_json(force=True) or {}
    index_name, entry, err = _index_or_error(body.get("index_name"))
    if err:
        return err

    key = (body.get("skill") or "").strip()
    with _skills_lock:
        skill = _load_skills().get(key)
    if not skill:
        return jsonify({"error": f"Ukjent skill: {key}"}), 404
    if index_name not in (skill.get("banks") or []):
        return jsonify({"error": f"Skillen «{skill.get('label') or key}» er ikke slått på for denne dokumentbanken."}), 400

    question = (body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Skriv et spørsmål — en skill svarer på spørsmålet, den har ingen egen oppgave å kjøre."}), 400

    top_k = int(skill.get("top_k") or DEFAULT_SKILL_TOP_K)
    user_filters = _build_filters(body.get("filters") or {})
    active = _active_filenames(index_name)
    active_filter = None
    if active is not None:
        if not active:
            return jsonify({"question": question, "skill": key, "index_name": index_name,
                            "answer": "Ingen aktive dokumenter i dokumentbanken.", "sources": []})
        active_filter = MetadataFilter(key="filename", value=active, operator=FilterOperator.IN)
    filters = _combine_and(user_filters, active_filter)

    # The stored entry for each chunk's document, for its title and link.
    bank_entries = list((await _read_doc_store()).get(index_name) or [])
    entry_by_file = {}
    for e in bank_entries:
        k = e.get("url") or os.path.basename((e.get("filnavn") or "").replace("\\", os.sep))
        if k:
            entry_by_file[k] = e

    name, endonym = LANGUAGES.get(body.get("language") or DEFAULT_LANGUAGE, LANGUAGES[DEFAULT_LANGUAGE])
    language = name if name == endonym else f"{name} ({endonym})"
    history = _skill_history(body.get("history"))
    dialog = bool(skill.get("dialog"))
    system = (skill["prompt"] + _SKILL_GROUNDING + (_SKILL_CHAT_NOTE if history else "")
              + (_SKILL_DIALOG_NOTE if dialog else "")
              + f"\n\nSPRÅK: Skriv svaret på {language}.")

    def _search_query():
        # "Hva med det andre?" finds nothing on its own; spell it out first.
        if not history:
            return question
        convo = "\n\n".join(f"Spørsmål: {q}\nSvar: {a[:800]}" for q, a in history)
        try:
            out = _extract_llm.invoke([
                SystemMessage(content=_SKILL_CONDENSE_PROMPT),
                HumanMessage(content=f"Samtalen så langt:\n\n{convo}\n\nOppfølgingsspørsmål: {question}"),
            ])
            rewritten = (out.content or "").strip().strip('"«»').strip()
            return rewritten[:500] or question
        except Exception as e:
            logging.warning("Skill follow-up rewrite failed, searching the question as asked: %s", e)
            return question

    def _run():
        search_query = _search_query()
        retriever = entry["index"].as_retriever(
            similarity_top_k=top_k, similarity_cutoff=SIMILARITY_CUTOFF, filters=filters)
        nodes = retriever.retrieve(search_query)
        sources, blocks, seen = [], [], set()
        for nws in nodes:
            node = getattr(nws, "node", nws)
            chunk_id = getattr(node, "id_", "") or getattr(node, "node_id", "")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            meta = getattr(node, "metadata", {}) or {}
            text = (getattr(node, "text", None) or "").strip()
            filename = meta.get("filename", "")
            doc = entry_by_file.get(filename) or {}
            tittel = doc.get("tittel") or meta.get("tittel") or filename
            page = meta.get("page_label") or meta.get("page")
            n = len(sources) + 1
            where = f", s. {page}" if page and str(filename).lower().endswith(".pdf") else ""
            blocks.append(f"[{n}] {tittel}{where}\n{text}")
            sources.append({
                "n":                 n,
                "filename":          filename,
                "tittel":            tittel,
                "publisert_av":      doc.get("publisert_av") or meta.get("publisert_av", ""),
                "publisert_arstall": doc.get("publisert_arstall") or meta.get("publisert_arstall"),
                "kilde_url":         doc.get("kilde_url") or meta.get("kilde_url", ""),
                "doc_link":          _doc_link(doc, index_name) if doc else "",
                "page_number":       page,
                "score":             round(float(getattr(nws, "score", 0.0) or 0.0), 4),
                "excerpt":           text[:600],
                "deep_link":         _citation_link(
                    meta.get("url"), meta.get("kilde_url"), meta.get("kilde_type"), page, text),
            })
        if not blocks and not dialog:
            return "Fant ingen tekst i dokumentbanken som ligner nok på spørsmålet til å svare.", sources, search_query
        if blocks:
            prompt = f"Spørsmål: {question}\n\nUtdrag fra dokumentbanken:\n\n" + "\n\n".join(blocks)
        else:
            # A dialogbasert skill gets to ask what the user is after instead.
            prompt = (f"Spørsmål: {question}\n\nSøket fant ingen utdrag i dokumentbanken som ligner nok på "
                      "spørsmålet. Du har derfor ikke noe kildegrunnlag for et faglig svar nå.")
        messages = [SystemMessage(content=system)]
        for q, a in history:
            messages += [HumanMessage(content=q), AIMessage(content=a)]
        messages.append(HumanMessage(content=prompt))
        response = _extract_llm.invoke(messages)
        return (response.content or "").strip(), sources, search_query

    loop = asyncio.get_event_loop()
    try:
        answer, sources, search_query = await loop.run_in_executor(None, _run)
    except Exception as e:
        logging.error("Skill query failed: %s", e, exc_info=True)
        return jsonify({"error": "Søket med skillen feilet."}), 500

    return jsonify({
        "question":    question,
        "skill":       key,
        "skill_label": skill.get("label") or key,
        "index_name":  index_name,
        "filters":     body.get("filters") or {},
        "answer":      answer,
        "sources":     sources,
        # What was actually searched — differs from `question` for a follow-up.
        "search_query": search_query,
        "turn":        len(history) + 1,
        "dialog":      dialog,
    })


# Bounds for caller-supplied numbers. Each one multiplies LLM work or context.
MAX_QUERY_TOP_K = 50
MAX_N_PERSONAS = 20
MAX_CHUNKS_PER_DOC = 32


def _num_param(value, field: str, default, lo, hi, cast=int):
    """`value` as a number within [lo, hi], or `default` when absent. Raises
    ValueError (→ 400) for anything else, instead of letting int()/float()
    blow up as a 500."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"«{field}» må være et tall.")
    try:
        v = cast(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"«{field}» må være et tall.") from None
    if not (lo <= v <= hi):  # also rejects NaN
        raise ValueError(f"«{field}» må være mellom {lo} og {hi}.")
    return v


def _last_param():
    """The ?last= event offset of a job poll."""
    return _num_param(request.args.get("last"), "last", 0, 0, 10**9)


def _parse_aggregate_body(body):
    if not isinstance(body, dict):
        body = {}
    question = body.get("question")
    return {
        "question":      question.strip() if isinstance(question, str) else "",
        "query_type":    body.get("query_type", "problems"),
        "n_personas":    _num_param(body.get("n_personas"), "n_personas", 3, 1, MAX_N_PERSONAS),
        "chunks_per_doc":_num_param(body.get("chunks_per_doc"), "chunks_per_doc", 4, 1, MAX_CHUNKS_PER_DOC),
        "filters":       body.get("filters") or {},
        "index_name":    body.get("index_name", ""),
        # Cross-document syntese is opt-in; per-document analysis is always returned.
        "include_aggregate": bool(body.get("include_aggregate", True)),
        # Output language for both extraction and syntese; unknown codes fall
        # back to Norwegian inside _language_directive.
        "language":      body.get("language") or "no",
    }



@app.post("/aggregate/stream")
async def aggregate_stream():
    """
    Start an aggregate job and return a job_id.
    The client then polls GET /aggregate/stream/<job_id> for progress events.
    """
    raw = await request.get_data(as_text=True)
    try:
        body = json.loads(raw) if raw else {}
    except Exception as e:
        logging.info("[/aggregate/stream] JSON parse error (%d bytes): %s", len(raw), e)
        body = {}
    if isinstance(body, dict):
        logging.info("[/aggregate/stream] query_type=%r question %s", body.get("query_type"),
                     _text_fingerprint(body.get("question")))
    try:
        params = _parse_aggregate_body(body)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    index_name, entry, err = _index_or_error(params.get("index_name"))
    if err:
        return err

    print(f"[/aggregate/stream] index={index_name} filters={params.get('filters')}", flush=True)
    # An empty question is allowed: the analysis is then driven by the query type's
    # system prompt (see _resolve_question in aggregate_workflow).

    _purge_old_jobs()  # drop results that have outlived their TTL
    if sum(1 for j in _jobs.values() if j.get("status") == "running") >= MAX_CONCURRENT_ANALYSES:
        return _too_busy("analyser")
    job_id = str(uuid.uuid4())
    cancel_event = threading.Event()
    _jobs[job_id] = {"status": "running", "events": [], "result": None, "cancel_event": cancel_event}

    loop = asyncio.get_event_loop()

    def _emit_job(item):
        if item is None:
            return
        _jobs[job_id]["events"].append(item)
        if item.get("event") == "result":
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result"] = item
            _jobs[job_id]["done_at"] = time.monotonic()
        elif item.get("event") == "error":
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["done_at"] = time.monotonic()
        elif item.get("event") == "cancelled":
            _jobs[job_id]["status"] = "cancelled"
            _jobs[job_id]["done_at"] = time.monotonic()

    class QueueProxy:
        def put_nowait(self, item): loop.call_soon_threadsafe(_emit_job, item)
        def put(self, item):        loop.call_soon_threadsafe(_emit_job, item)

    def _run():
        try:
            state = {**params,
                "document_store_path": entry["doc_store_path"],
                "index_name": index_name,
                "index": entry["index"], "llm": _extract_llm,
                "extract_llm": _extract_llm, "aggregate_llm": _aggregate_llm,
                # Effective (possibly user-edited) prompts for this query type.
                "query_type_cfg": _effective_cfg(params["query_type"]),
                "documents": [], "per_doc_findings": [], "result": None,
                "event_queue": QueueProxy(),
                "cancel_event": cancel_event,
            }
            final = aggregate_graph.invoke(state)
            if cancel_event.is_set():
                loop.call_soon_threadsafe(_emit_job, {"event": "cancelled", "message": "Avbrutt av bruker"})
                return
            per_doc = [
                {
                    "tittel":            f.tittel,
                    "filename":          f.filename,
                    "kilde_url":         f.kilde_url,
                    "doc_link":          f.doc_link,
                    "publisert_av":      f.publisert_av,
                    "publisert_arstall": f.publisert_arstall,
                    "findings":          f.findings,
                    "structured":        f.structured,
                    "chunks":            [
                        {
                            "page":      c.page,
                            "excerpt":   c.excerpt,
                            # Deep link to the original source (URL entry or materialized file).
                            "deep_link": _citation_link(
                                f.filename if _looks_like_web_url(f.filename) else None,
                                f.kilde_url, f.kilde_type, c.page, c.excerpt),
                        }
                        for c in f.chunks
                    ],
                }
                for f in (final.get("per_doc_findings") or [])
                if f.findings or f.structured
            ]
            loop.call_soon_threadsafe(_emit_job, {
                "event":            "result",
                **(final["result"] or {}),
                "index_name":       index_name,
                "per_doc_findings": per_doc,
            })
        except Exception as e:
            logging.error("[/aggregate/stream] failed: %s", e, exc_info=True)
            message = (str(e) if isinstance(e, aggregate_workflow.BankNotFoundError)
                       else "Analysen feilet. Prøv igjen, eller kontakt administrator.")
            loop.call_soon_threadsafe(_emit_job, {"event": "error", "message": message})
        finally:
            # Runs on the loop after any terminal event this thread queued. If
            # there was none (a BaseException escaped), end the job so it
            # doesn't hold an analysis slot until the TTL purge.
            loop.call_soon_threadsafe(_ensure_terminal)

    def _ensure_terminal():
        if _jobs.get(job_id, {}).get("status") == "running":
            _emit_job({"event": "error", "message": "Analysen feilet. Prøv igjen, eller kontakt administrator."})

    loop.run_in_executor(_analysis_executor, _run)

    return jsonify({"job_id": job_id})


@app.post("/aggregate/cancel/<job_id>")
async def aggregate_cancel(job_id):
    """Request cancellation of a running aggregate job."""
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    if job["status"] != "running":
        return jsonify({"ok": True, "status": job["status"], "message": "Already finished"})
    cancel_event = job.get("cancel_event")
    if cancel_event is not None:
        cancel_event.set()
    return jsonify({"ok": True, "status": "cancelling"})


@app.get("/aggregate/stream/<job_id>")
async def aggregate_stream_poll(job_id):
    """
    Poll for job progress. Returns all events since last_index.
    GET /aggregate/stream/<job_id>?last=0
    """
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    try:
        last = _last_param()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    new_events = job["events"][last:]
    status = job["status"]
    total  = len(job["events"])

    # Finished jobs of every kind stay readable (a second tab may poll the
    # same job) until _purge_old_jobs drops them after JOB_TTL_SECONDS.

    return jsonify({
        "status": status,
        "events": new_events,
        "total":  total,
    })


def _xml_safe(text) -> str:
    """Remove characters invalid in XML 1.0 (NULL bytes and control chars)."""
    import re
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', str(text or ''))


def _add_hyperlink(paragraph, url: str, text: str):
    """Append a clickable hyperlink run to a python-docx paragraph."""
    from docx.oxml.shared import OxmlElement, qn
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    r_pr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    r_pr.append(u)
    new_run.append(r_pr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


# ── Report model: one structure, two renderers (.docx and .pdf) ──────────────
# The report is walked once into a flat list of heading/paragraph blocks, then
# rendered to either format. Keeping the traversal in one place is what lets the
# Word and PDF versions carry the same content.

def _source_labels(sources) -> str:
    """Render an aggregate item's 'sources' (dicts or strings) as 'Tittel (s. 1, 2)'."""
    labels = []
    for s in sources or []:
        if isinstance(s, dict):
            tittel = s.get("tittel") or ""
            pages = s.get("pages") or []
            labels.append(tittel + (f" (s. {', '.join(str(pg) for pg in pages)})" if pages else ""))
        else:
            labels.append(str(s))
    return "; ".join(_xml_safe(l) for l in labels)


def _norm_title(s: str) -> str:
    """Loose key for matching a finding's source back to the document it came
    from — the two are produced by different LLM passes, so spacing and casing
    can't be relied on."""
    return " ".join((s or "").split()).casefold()


def _chunks_for(entry, pages):
    """Passages from one document backing one finding. When the finding names
    pages, those win; otherwise everything the document contributed is shown,
    since narrowing further would be guesswork."""
    chunks = entry.get("chunks") or []
    if not pages:
        return chunks
    want = {str(p).strip() for p in pages if p not in (None, "")}
    hit = [c for c in chunks if str(c.get("page")).strip() in want]
    return hit or chunks


# A block is a heading or a paragraph built from styled runs. A run is a piece of
# text that may be bold, italic, or a hyperlink. Paragraph `style` is one of
# None, "bullet", "bullet2" (a nested bullet) or "quotehead".
def _run(text, *, b=False, i=False, href=None):
    return {"s": _xml_safe(text), "b": b, "i": i, "href": (href or "").strip() or None}


def _h(level, text=None, runs=None):
    return {"t": "heading", "level": level, "runs": runs if runs is not None else [_run(text or "")]}


def _p(runs=None, *, text=None, style=None, b=False, i=False):
    if runs is None:
        runs = [_run(text or "", b=b, i=i)]
    return {"t": "para", "style": style, "runs": runs}


def _report_blocks(result: dict) -> list:
    """Walk one analysis result into heading/paragraph blocks — the single source
    of truth that both the .docx and .pdf renderers consume."""
    OUTPUT_KEYS = {
        "problems": "problems", "moments": "moments", "personas": "personas",
        "free": "findings", "strategisk_risiko": "risikoomrader",
    }
    qt      = result.get("query_type", "")
    idx     = result.get("index_name", "")
    cfg     = _effective_cfg(qt) or {}
    items   = result.get(OUTPUT_KEYS.get(qt, "findings"), [])
    per_doc = result.get("per_doc_findings", [])

    blocks: list = []
    add = blocks.append

    def doc_heading(entry, level):
        parts = [(entry.get("tittel") or entry.get("filename") or "").strip()]
        if (entry.get("publisert_av") or "").strip():
            parts.append(entry["publisert_av"].strip())
        if entry.get("publisert_arstall") not in (None, ""):
            parts.append(str(entry["publisert_arstall"]))
        label = " - ".join(p for p in parts if p)
        add(_h(level, runs=[_run(label, href=entry.get("kilde_url"))]))

    def add_bullets(label, values, style="bullet"):
        values = [v for v in (values or []) if str(v).strip()]
        if not values:
            return
        if label:
            add(_p(text=label, b=True))
        for v in values:
            add(_p(text=str(v), style=style))

    def add_quotes(chunks):
        for chunk in chunks or []:
            excerpt = (chunk.get("excerpt") or "").strip()
            if not excerpt:
                continue
            runs = []
            page = chunk.get("page")
            if page is not None:
                runs.append(_run(f"[Side {page}] ", b=True))
            runs.append(_run(f"«{excerpt}»", i=True))
            deep = (chunk.get("deep_link") or "").strip()
            if deep:
                runs.append(_run("  "))
                runs.append(_run("↗ åpne sitatet på nettsiden", href=deep))
            add(_p(runs=runs, style="bullet2"))

    def add_chunk_references(chunks):
        chunks = chunks or []
        if not chunks:
            return
        add(_p(text="Kildehenvisninger:", style="quotehead"))
        for chunk in chunks:
            page = chunk.get("page")
            excerpt = (chunk.get("excerpt") or "").strip()
            deep = (chunk.get("deep_link") or "").strip()
            runs = []
            if page is not None:
                runs.append(_run(f"[Side {page}]  ", b=True))
            runs.append(_run(excerpt))
            if deep:
                runs.append(_run("  "))
                runs.append(_run("↗ åpne sitatet på nettsiden", href=deep))
            add(_p(runs=runs, style="bullet2"))

    def structured_doc_body(entry):
        s = entry.get("structured") or {}
        notes = _spec_fields(cfg, "doc_notes")
        lead = [f for f in notes if f.get("lead")]
        tail = [f for f in notes if not f.get("lead")]

        def note(field):
            if not s.get(field["key"]):
                return
            add(_p(runs=[_run(f"{field['label']}: ", b=True), _run(str(s[field["key"]]))]))

        for field in lead:
            note(field)
        for field in _spec_fields(cfg, "doc_fields"):
            add_bullets(f"{field['label']}:", s.get(field["key"]))
        for field in tail:
            note(field)
        if not s:
            for finding in entry.get("findings", []):
                add(_p(text=finding, style="bullet"))
        add_chunk_references(entry.get("chunks"))

    def render_structured_findings_detail():
        by_title = {}
        for entry in per_doc:
            key = _norm_title(entry.get("tittel") or entry.get("filename") or "")
            if key and key not in by_title:
                by_title[key] = entry
        cited = set()
        add(_h(2, "Analyse per funn"))
        add(_p(text="Hva som er trukket ut av hvert dokument bak det enkelte funnet.", i=True))
        for item in items:
            add(_h(3, item.get("label", "")))
            if item.get("beskrivelse"):
                add(_p(text=item["beskrivelse"]))
            sources = item.get("sources") or []
            if not sources:
                add(_p(text="Ingen kilder er registrert for dette funnet.", i=True))
                continue
            for s in sources:
                if isinstance(s, dict):
                    tittel, pages = s.get("tittel") or "", s.get("pages") or []
                else:
                    tittel, pages = str(s), []
                entry = by_title.get(_norm_title(tittel))
                if entry is None:
                    runs = [_run(tittel, b=True)]
                    if pages:
                        runs.append(_run(f" (s. {', '.join(str(pg) for pg in pages)})"))
                    runs.append(_run("  — ingen utdrag tilgjengelig", i=True))
                    add(_p(runs=runs, style="bullet"))
                    continue
                cited.add(_norm_title(tittel))
                doc_heading(entry, 4)
                sd = entry.get("structured") or {}
                for field in _spec_fields(cfg, "doc_notes"):
                    if field.get("lead") and sd.get(field["key"]):
                        add(_p(runs=[_run(f"{field['label']}: ", b=True), _run(str(sd[field["key"]]))]))
                first = _spec_fields(cfg, "doc_fields")[:1]
                extracted = (sd.get(first[0]["key"]) if first else None) or entry.get("findings")
                add_bullets("Trukket ut fra dokumentet:", extracted)
                add_quotes(_chunks_for(entry, pages))
        leftovers = [e for e in per_doc
                     if _norm_title(e.get("tittel") or e.get("filename") or "") not in cited]
        if leftovers:
            add(_h(2, "Dokumenter uten sitater i funnene over"))
            for entry in leftovers:
                doc_heading(entry, 3)
                structured_doc_body(entry)

    def render_structured_report():
        top_fields  = _spec_fields(cfg, "agg_top_fields")
        item_fields = _spec_fields(cfg, "agg_item_fields")
        lead = [f for f in top_fields if f.get("lead")]
        tail = [f for f in top_fields if not f.get("lead")]
        if result.get("aggregated") and (items or any(result.get(f["key"]) for f in top_fields)):
            add(_h(2, "Syntese på tvers av dokumentene"))
            for field in lead:
                add_bullets(f"{field['label']}:", result.get(field["key"]))
            for item in items:
                add(_h(3, item.get("label", "")))
                if item.get("beskrivelse"):
                    add(_p(text=item["beskrivelse"]))
                for field in item_fields:
                    add_bullets(f"{field['label']}:", item.get(field["key"]))
                if item.get("sources"):
                    add(_p(runs=[_run("Kilder: "), _run(_source_labels(item["sources"]), i=True)]))
            for field in tail:
                add_bullets(f"{field['label']}:", result.get(field["key"]))
        if per_doc and result.get("aggregated") and items:
            render_structured_findings_detail()
        elif per_doc:
            add(_h(2, "Analyse per dokument"))
            for entry in per_doc:
                doc_heading(entry, 3)
                structured_doc_body(entry)

    def render_findings_detail():
        by_title = {}
        for entry in per_doc:
            key = _norm_title(entry.get("tittel") or entry.get("filename") or "")
            if key and key not in by_title:
                by_title[key] = entry
        cited = set()
        add(_h(2, "Funnene i detalj"))
        for item in items:
            add(_h(3, item.get("label", "")))
            if item.get("description"):
                add(_p(text=item["description"]))
            sources = item.get("sources") or []
            if not sources:
                add(_p(text="Ingen kilder er registrert for dette funnet.", i=True))
                continue
            for s in sources:
                if isinstance(s, dict):
                    tittel, pages = s.get("tittel") or "", s.get("pages") or []
                else:
                    tittel, pages = str(s), []
                key = _norm_title(tittel)
                entry = by_title.get(key)
                if entry is None:
                    runs = [_run(tittel, b=True)]
                    if pages:
                        runs.append(_run(f" (s. {', '.join(str(pg) for pg in pages)})"))
                    runs.append(_run("  — ingen sitater tilgjengelig", i=True))
                    add(_p(runs=runs, style="bullet"))
                    continue
                cited.add(key)
                doc_heading(entry, 4)
                add_quotes(_chunks_for(entry, pages))
        leftovers = [e for e in per_doc
                     if _norm_title(e.get("tittel") or e.get("filename") or "") not in cited]
        if leftovers:
            add(_h(2, "Dokumenter uten sitater i funnene over"))
            for entry in leftovers:
                doc_heading(entry, 3)
                for finding in entry.get("findings", []):
                    add(_p(text=finding, style="bullet"))
                add_quotes(entry.get("chunks") or [])

    # ── Header, shared by every shape ──
    add(_h(1, result.get("question", "Rapport")))
    add(_p(runs=[_run(f"Query type: {qt}", b=True)]))
    if idx:
        add(_p(text=f"Index: {idx}"))
    add(_p(text=f"Generert: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}"))
    add(_p(text=(f"{result.get('documents_visited', 0)} dokumenter besøkt · "
                 f"{result.get('documents_with_findings', 0)} med funn · "
                 f"{len(items)} resultater")))

    if cfg.get("structured"):
        render_structured_report()
        return blocks

    if items:
        add(_h(2, "Aggregerte funn"))
        for item in items:
            add(_h(3, item.get("label", "")))
            if item.get("description"):
                add(_p(text=item["description"]))
            for challenge in item.get("challenges") or []:
                add(_p(text=challenge, style="bullet"))
            if item.get("needs"):
                add(_p(text="Behov:", b=True))
                for need in item["needs"]:
                    add(_p(text=need, style="bullet"))
            if item.get("sources"):
                add(_p(runs=[_run("Kilder: "), _run(_source_labels(item["sources"]), i=True)]))

    if items:
        render_findings_detail()
    elif per_doc:
        add(_h(2, "Analyse per dokument"))
        for entry in per_doc:
            doc_heading(entry, 3)
            for finding in entry.get("findings", []):
                add(_p(text=finding, style="bullet"))
            add_quotes(entry.get("chunks") or [])

    return blocks


def _render_docx(blocks) -> bytes:
    """Render the block model to a Word document."""
    from docx import Document

    doc = Document()
    STYLE = {"bullet": "List Bullet", "bullet2": "List Bullet 2", "quotehead": "Intense Quote"}
    for blk in blocks:
        if blk["t"] == "heading":
            p = doc.add_heading("", level=blk["level"])
        else:
            style = STYLE.get(blk.get("style"))
            p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
        for run in blk["runs"]:
            if run.get("href"):
                _add_hyperlink(p, run["href"], run["s"])
            else:
                r = p.add_run(run["s"])
                if run.get("b"):
                    r.bold = True
                if run.get("i"):
                    r.italic = True
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _render_pdf(blocks) -> bytes:
    """Render the block model to a PDF (reportlab, pure Python — no Word/LibreOffice).
    Same content as the .docx; layout is reportlab's own."""
    import html as _html
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, ListFlowable, ListItem

    ss = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=10.5, leading=15, spaceAfter=4)
    hstyles = {
        1: ParagraphStyle("H1", parent=ss["Heading1"], spaceBefore=2, spaceAfter=8),
        2: ParagraphStyle("H2", parent=ss["Heading2"], spaceBefore=14, spaceAfter=6),
        3: ParagraphStyle("H3", parent=ss["Heading3"], spaceBefore=10, spaceAfter=4),
        4: ParagraphStyle("H4", parent=ss["Heading4"], spaceBefore=8, spaceAfter=3),
    }

    def inline(runs):
        out = []
        for r in runs:
            # reportlab's mini-markup is XML; the arrow glyph isn't in the base
            # font, so drop it in the PDF (the link text still reads fine).
            t = _html.escape((r["s"] or "").replace("↗", "")).replace("\n", "<br/>")
            if r.get("href"):
                href = _html.escape(r["href"], quote=True)
                t = f'<a href="{href}" color="#0563C1"><u>{t}</u></a>'
            else:
                if r.get("b"):
                    t = f"<b>{t}</b>"
                if r.get("i"):
                    t = f"<i>{t}</i>"
            out.append(t)
        return "".join(out) or "&nbsp;"

    flow = []
    for blk in blocks:
        if blk["t"] == "heading":
            flow.append(Paragraph(inline(blk["runs"]), hstyles.get(blk["level"], hstyles[4])))
            continue
        para = Paragraph(inline(blk["runs"]), body)
        style = blk.get("style")
        if style in ("bullet", "bullet2"):
            indent = 14 if style == "bullet" else 30
            flow.append(ListFlowable(
                [ListItem(para, leftIndent=indent + 8, value="•")],
                bulletType="bullet", start="•", leftIndent=indent, bulletFontSize=7,
            ))
        else:
            flow.append(para)

    buf = BytesIO()
    SimpleDocTemplate(
        buf, pagesize=A4, title="Rapport",
        topMargin=18 * mm, bottomMargin=18 * mm, leftMargin=20 * mm, rightMargin=20 * mm,
    ).build(flow)
    return buf.getvalue()


def _generate_report_docx(result: dict) -> bytes:
    return _render_docx(_report_blocks(result))


def _generate_report_pdf(result: dict) -> bytes:
    return _render_pdf(_report_blocks(result))


_REPORT_FORMATS = {
    "docx": (_generate_report_docx,
             "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "pdf":  (_generate_report_pdf, "application/pdf"),
}


@app.get("/aggregate/report/<job_id>")
async def aggregate_report(job_id):
    # ?format=docx (default) or pdf — same content, two renderers. The job is kept
    # so both variants can be downloaded from the one finished analysis.
    fmt = (request.args.get("format") or "docx").lower()
    if fmt not in _REPORT_FORMATS:
        return jsonify({"error": f"Unknown format '{fmt}' — use docx or pdf"}), 400
    generate, mimetype = _REPORT_FORMATS[fmt]

    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found — may have expired"}), 404
    if job["status"] != "done":
        return jsonify({"error": "Job not finished yet"}), 400

    result = job.get("result") or {}
    loop = asyncio.get_event_loop()
    try:
        data = await loop.run_in_executor(None, generate, result)
    except Exception as e:
        logging.error("Report generation (%s) failed: %s", fmt, e, exc_info=True)
        return jsonify({"error": "Report generation failed"}), 500

    from quart import Response
    question_slug = "".join(c if c.isalnum() else "_" for c in result.get("question", "rapport")[:40])
    filename = f"{question_slug}.{fmt}"
    return Response(
        data,
        mimetype=mimetype,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"},
    )


# ── Admin API ────────────────────────────────────────────────────────────────
# Manage document_store.json + uploaded files + trigger reindex jobs from the UI

# Shared with materialize_sources and the reindex job (see json_store).
_doc_store_lock = json_store.DOC_STORE_LOCK
_reindex_jobs: dict = {}
# bank name → id of the reindex job building it. Only touched on the event
# loop (the job thread releases it through call_soon_threadsafe), so a check
# and a claim can't interleave.
_active_builds: dict = {}


def _safe_index_name(name: str) -> str:
    if not name or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError(f"Invalid index_name: {name!r}")
    # Names starting with "_" are the server's own folders under INDEX_STORAGE
    # and DATA_DIR (e.g. _user_history); a bank by that name could overwrite
    # or delete them (audit H2).
    if name.startswith("_"):
        raise ValueError(f"Banknavn som starter med «_» er reservert: {name!r}")
    return name


MAX_FILENAME_BYTES = 255  # the usual file-system limit for one name


def _safe_filename(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/"))
    if not base or base in (".", "..") or "/" in base or "\\" in base:
        raise ValueError(f"Invalid filename: {name!r}")
    if len(base.encode("utf-8")) > MAX_FILENAME_BYTES:
        raise ValueError(f"Filnavnet er for langt (over {MAX_FILENAME_BYTES} byte). "
                         "Gi filen et kortere navn og last den opp på nytt.")
    return base


def _check_upload_ext(fname: str) -> None:
    """Reject upload filenames whose extension the ingest pipeline can't read."""
    ext = os.path.splitext(fname)[1].lower()
    if ext in ALLOWED_UPLOAD_EXTS:
        return
    if ext == ".doc":
        raise ValueError(
            "Gammelt Word-format (.doc) støttes ikke. Lagre dokumentet som .docx "
            "(Fil → Lagre som → Word-dokument) og last det opp på nytt."
        )
    raise ValueError(
        f"Filtypen '{ext or '(ingen)'}' støttes ikke. "
        f"Tillatte typer: {', '.join(sorted(ALLOWED_UPLOAD_EXTS))}."
    )


def _validate_json_filnavn(filnavn: str) -> None:
    """A JSON-supplied `filnavn` must resolve to a path inside DATA_DIR — otherwise
    a crafted entry could point ingest/metadata reads at an arbitrary server file
    (LFI). Absolute paths outside DATA_DIR and traversal are rejected. Any index's
    subdirectory under DATA_DIR is allowed, so cross-index seeding still works."""
    if not filnavn:
        return
    root = os.path.realpath(DATA_DIR)
    real = os.path.realpath(filnavn if os.path.isabs(filnavn) else os.path.join(root, filnavn))
    if not (real == root or real.startswith(root + os.sep)):
        raise ValueError("Ugyldig 'filnavn' — må ligge i dokumentområdet (DATA_DIR).")


def _files_dir_for(index_name: str) -> str:
    return os.path.join(DATA_DIR, _safe_index_name(index_name))


# What a document is, as opposed to what it says. These are carried on every
# node as labels — /query filters on them and the views show them — and none of
# them is an embedding, so they can be rewritten on a built index.
NODE_META_FIELDS = (
    "tittel", "publisert_arstall", "publisert_av", "type_kilde", "malgruppe",
    "antall_deltakere", "segment", "dokumentkategori", "oppsummering",
    "kilde_url", "kilde_type",
)


def _meta_values(entry: dict) -> dict:
    """An entry's labels, normalised the way ingest writes them."""
    return {
        f: entry.get(f) if f == "publisert_arstall" else (entry.get(f) or "")
        for f in NODE_META_FIELDS
    }


def _path_variants(value: str) -> set[str]:
    """A path or URL as the other side may spell it: ingest stores an absolute
    source_file and a bare filename, the list stores a relative path."""
    v = (value or "").strip().replace("\\", "/")
    if not v:
        return set()
    return {v, v.rsplit("/", 1)[-1]}


def _entry_node_keys(entry: dict) -> set[str]:
    return _path_variants(entry.get("url") or "") | _path_variants(entry.get("filnavn") or "")


def _node_keys(meta: dict) -> set[str]:
    keys = set()
    for field in ("filename", "source_file", "url"):
        keys |= _path_variants(meta.get(field) if isinstance(meta.get(field), str) else "")
    return keys


def _refresh_index_metadata(name: str, idx, entries: list[dict]) -> int:
    """Write the document list's labels onto the nodes of a loaded index.

    Called on load and after an edit. Nothing is persisted: the list is the
    source of truth and this runs again on every load, so the index files only
    catch up when the document is next built — which no one sees, because no
    query reads them without going through here first.
    """
    by_key: dict[str, dict] = {}
    for entry in entries or []:
        values = _meta_values(entry)
        for key in _entry_node_keys(entry):
            by_key[key] = values
    if not by_key:
        return 0

    docstore = idx.storage_context.docstore
    vec_data = getattr(getattr(idx, "vector_store", None), "_data", None)
    vec_meta = getattr(vec_data, "metadata_dict", None)

    changed = []
    for node_id, node in list(docstore.docs.items()):
        meta = node.metadata or {}
        values = next((by_key[k] for k in _node_keys(meta) if k in by_key), None)
        if values is None or all(meta.get(f) == v for f, v in values.items()):
            continue
        node.metadata.update(values)
        changed.append(node)
        if isinstance(vec_meta, dict) and isinstance(vec_meta.get(node_id), dict):
            vec_meta[node_id].update(values)

    if changed:
        docstore.add_documents(changed, allow_update=True)
        print(f"[meta] '{name}': refreshed labels on {len(changed)} node(s)", flush=True)
    return len(changed)


def _refresh_loaded_index(name: str, idx, doc_store_path: str) -> None:
    """Best-effort: stale labels are cosmetic, a failed index load is not."""
    try:
        _refresh_index_metadata(name, idx, _read_doc_store_entries(doc_store_path, name))
    except Exception as e:
        logging.warning("Metadata refresh failed for %s: %s", name, e)


def _load_full_doc_store() -> dict:
    if not os.path.isfile(DOCUMENT_STORE_PATH):
        return {}
    with open(DOCUMENT_STORE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _save_full_doc_store(data: dict) -> None:
    json_store.write_json(DOCUMENT_STORE_PATH, data)
    # Mirror to blob (no-op outside Azure)
    azure_blob.upload_document_store(DOCUMENT_STORE_PATH)


def _load_doc_store_locked() -> dict:
    with _doc_store_lock:
        return _load_full_doc_store()


async def _read_doc_store() -> dict:
    """document_store.json, read in a worker thread: it lives on the SMB share,
    and the lock may be held by a job thread, so neither belongs on the event
    loop (audit H7)."""
    return await asyncio.to_thread(_load_doc_store_locked)


async def _update_doc_store(fn):
    """Run fn(data) -> result under the store lock in a worker thread, on a
    fresh read. fn mutates `data` in place and returns (result, changed); the
    store is written only when changed is true."""
    def _work():
        with _doc_store_lock:
            data = _load_full_doc_store()
            result, changed = fn(data)
            if changed:
                _save_full_doc_store(data)
            return result
    return await asyncio.to_thread(_work)


def _entry_admin_key(entry: dict) -> str:
    return entry.get("url") or entry.get("filnavn") or ""


def _forget_ingested_key(name: str, entry: dict) -> dict:
    """Drop one entry's key from the ingest manifest so the next build reads the
    document again and replaces its nodes.

    Deliberately non-destructive: nothing is removed from the vector index here.
    That keeps list edits undoable — the dokumentbank only changes when a build
    runs, and that build both prunes deleted documents and re-reads changed ones.
    """
    result = {"manifest_cleared": False, "error": ""}
    if not entry:
        return result
    try:
        from utils.create_lab_vectorindex.ingest_pdfs import (
            _entry_key, _load_processed_doc_ids, _update_processed_doc_ids, manifest_lock,
        )
        key = _entry_key(entry)
        with manifest_lock(INDEX_STORAGE, name):
            if key in _load_processed_doc_ids(INDEX_STORAGE, name):
                _update_processed_doc_ids(INDEX_STORAGE, name, remove={key})
                result["manifest_cleared"] = True
    except Exception as e:
        logging.warning("Manifest update failed for %s in %s: %s", entry, name, e)
        result["error"] = "Kunne ikke oppdatere manifestet."
    return result


# ── Query-type prompt overrides ───────────────────────────────────────────────
# Stored as {query_type: {field: text}} — only fields that differ from the
# built-in QUERY_TYPES defaults are kept, so deleting an entry resets to default.
_prompts_lock = threading.Lock()


def _load_prompt_overrides() -> dict:
    if not os.path.isfile(PROMPTS_STORE_PATH):
        return {}
    try:
        with open(PROMPTS_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Could not read prompt overrides at %s: %s", PROMPTS_STORE_PATH, e)
        return {}


# Settings files are mirrored to blob from one background thread, so the
# upload (a network call when blob sync is on) never runs while the caller
# holds the store's lock: event-loop handlers take those locks too. One worker
# keeps the uploads in order; each uploads the file as it is at that moment.
_blob_mirror_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blob-mirror")


def _mirror_settings_to_blob(path: str, blob_name: str) -> None:
    if not azure_blob.ENABLED:
        return

    def _upload():
        try:
            if not azure_blob.upload_file(path, blob_name):
                logging.warning("Blob mirror of %s did not upload", blob_name)
        except Exception as e:
            logging.error("Blob mirror of %s failed: %s", blob_name, e, exc_info=True)
    _blob_mirror_executor.submit(_upload)


def _save_prompt_overrides(data: dict) -> None:
    json_store.write_json(PROMPTS_STORE_PATH, data)
    _mirror_settings_to_blob(PROMPTS_STORE_PATH, PROMPTS_BLOB_NAME)


# ── Custom analysetyper ───────────────────────────────────────────────────────
# Types defined at runtime rather than compiled in. Stored whole, since there is
# no built-in default for them to override.
_custom_qt_lock = threading.Lock()

CUSTOM_QT_TEXT_FIELDS = (
    "label", "description", "default_question",
    "extract_system", "extract_prompt", "aggregate_system", "aggregate_prompt",
)
# Without these the analysis has no instruction to run; the rest can be blank.
CUSTOM_QT_REQUIRED = ("label", "extract_system", "aggregate_system")

# Set by the wizard, not typed by hand: the shape of the JSON a structured
# template asks for, plus the answers it was built from so it can be reopened.
CUSTOM_QT_SPEC_FIELDS = (
    "structured", "doc_fields", "doc_notes",
    "agg_items_key", "agg_items_label", "agg_item_fields", "agg_top_fields", "wizard",
)


def _load_custom_query_types() -> dict:
    if not os.path.isfile(CUSTOM_QT_STORE_PATH):
        return {}
    try:
        with open(CUSTOM_QT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Could not read custom query types at %s: %s", CUSTOM_QT_STORE_PATH, e)
        return {}


def _save_custom_query_types(data: dict) -> None:
    json_store.write_json(CUSTOM_QT_STORE_PATH, data)
    _mirror_settings_to_blob(CUSTOM_QT_STORE_PATH, CUSTOM_QT_BLOB_NAME)


def _check_aggregate_prompt(text: str) -> None:
    """aggregate_system is .format()-ed at run time, so every literal brace must
    be doubled. Catch it here rather than as a KeyError after the per-document
    pass has already run."""
    try:
        (text or "").format(n_personas=1)
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(
            "Instruksjonen for oppsummeringen inneholder klammeparenteser som ikke "
            f"kan tolkes ({e}). JSON-eksempler må ha doble klammer: "
            '{{"items": [...]}} i stedet for {"items": [...]}.'
        )


# ── Analysemal-veiviseren ─────────────────────────────────────────────────────
# The wizard asks what the analysis should look for and what it should hand back;
# the four prompts are written from those answers here, on the server, so the
# preview the author approves is the text the analysis actually runs. Its own
# answers are stored alongside (`wizard`), so the template can be reopened and
# changed in the same terms it was written in — rather than by editing prose that
# has to stay in step with a JSON example further down.
#
# Shape is Strategisk risiko's: per document a JSON object with a list per
# declared field, and across documents a list of items each carrying the same
# fields, under `temaer`.

WIZARD_ITEMS_KEY = "temaer"
MAX_WIZARD_FIELDS = 12
MAX_WIZARD_RULES = 20

# How the synthesis merges findings, ticked in the wizard. The sentences live
# here so every template states a rule the same way, and the client shows them
# verbatim — what is ticked is what the model reads.
WIZARD_AGG_RULES = {
    "monstre":      "Identifiser mønstre som går igjen på tvers av dokumentene.",
    "sla_sammen":   "Slå sammen funn som overlapper eller beskriver det samme, i stedet for å gjenta dem.",
    "kilder":       "Oppgi for hvert funn hvilke dokumenter (titler) som peker i samme retning.",
    "flere_kilder": "Prioriter funn som støttes av flere dokumenter, og si tydelig fra når et funn bare bygger på ett.",
    "sorter":       "List de best underbygde funnene først.",
    "ikke_nytt":    "Ikke legg til funn som ikke finnes i analysene per dokument.",
}
# Not a sentence of its own: carries the concept definitions from the
# per-document step into the synthesis as well.
WIZARD_AGG_CONCEPTS = "begreper"


def _esc_braces(text: str) -> str:
    """aggregate_system goes through .format() before it is sent, so text written
    by an author has its braces doubled — a JSON example in an instruction is
    something to show the model, not a placeholder to substitute."""
    return (text or "").replace("{", "{{").replace("}", "}}")


def _clean_spec_fields(raw, what: str, *, required=True) -> list[dict]:
    """Validate one list of author-defined JSON fields → [{key, label, ...}]."""
    if raw in (None, ""):
        raw = []
    if not isinstance(raw, list):
        raise ValueError(f"{what}: forventet en liste med felt.")
    out, seen = [], set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"{what}: hvert felt må være et objekt.")
        key = (entry.get("key") or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{2,40}", key):
            raise ValueError(
                f"{what}: ugyldig feltnøkkel {entry.get('key')!r}. "
                "Bruk 2-40 tegn: små bokstaver, tall og understrek."
            )
        if key in ("relevant", "label", "beskrivelse", "sources", WIZARD_ITEMS_KEY):
            raise ValueError(f"{what}: «{key}» er reservert og kan ikke brukes som feltnøkkel.")
        if key in seen:
            raise ValueError(f"{what}: feltnøkkelen «{key}» er brukt mer enn én gang.")
        seen.add(key)
        label = (entry.get("label") or "").strip()
        if not label:
            raise ValueError(f"{what}: feltet «{key}» mangler en overskrift.")
        field = {"key": key, "label": label}
        desc = (entry.get("beskrivelse") or entry.get("description") or "").strip()
        if desc:
            field["beskrivelse"] = desc
        if entry.get("lead"):
            field["lead"] = True
        if entry.get("context") is False:
            field["context"] = False
        # tone marks a field with a coloured margin stripe. Legacy value
        # "danger" (red) is still accepted; otherwise a #rrggbb colour.
        tone = (entry.get("tone") or "").strip()
        if tone:
            if tone != "danger" and not re.fullmatch(r"#[0-9a-fA-F]{6}", tone):
                raise ValueError(f"{what}: ugyldig strekfarge {tone!r} (bruk #rrggbb).")
            field["tone"] = tone
        out.append(field)
    if required and not out:
        raise ValueError(f"{what}: legg til minst ett felt.")
    if len(out) > MAX_WIZARD_FIELDS:
        raise ValueError(f"{what}: høyst {MAX_WIZARD_FIELDS} felt.")
    return out


def _clean_wizard_spec(raw) -> dict:
    """Validate the wizard's answers → the spec the template is written from."""
    if not isinstance(raw, dict):
        raise ValueError("Veiviseren sendte ingen svar å bygge malen av.")

    spec = {
        "rolle":           (raw.get("rolle") or "").strip(),
        "oppdrag":         (raw.get("oppdrag") or "").strip(),
        "svarstil":        (raw.get("svarstil") or "").strip(),
        "irrelevant_regel": (raw.get("irrelevant_regel") or "").strip(),
        "agg_rolle":       (raw.get("agg_rolle") or "").strip(),
        # A spec from before the summary had parts kept all of it in one free
        # text. That text is the task now, and nothing is added around it.
        "agg_oppdrag":     (raw.get("agg_oppdrag") or raw.get("agg_instruksjon") or "").strip(),
        "agg_svarstil":    (raw.get("agg_svarstil") or "").strip(),
        # True: the synthesis answers in the same style as the documents.
        "agg_svarstil_lik": bool(raw.get("agg_svarstil_lik")),
    }
    if not spec["oppdrag"]:
        raise ValueError("Skriv hva analysen skal spørre hvert dokument om.")
    if not spec["agg_oppdrag"]:
        raise ValueError("Skriv hva oppsummeringen skal gjøre på tvers av dokumentene.")

    # Aggregation rules are author-editable free text: a list of {text, on}.
    # Older specs (and the built-in seeds) instead carry a list of keys in
    # `agg_regler`; map those to their canonical sentences so both shapes compose
    # identically. `agg_begreper` carries the concept definitions into the
    # synthesis (was the "begreper" key in agg_regler).
    raw_rules = raw.get("agg_rules")
    if raw_rules is None:
        regler = raw.get("agg_regler") or []
        if not isinstance(regler, list):
            raise ValueError("Reglene for oppsummeringen må være en liste.")
        chosen = set(regler)
        raw_rules = [{"text": WIZARD_AGG_RULES[k], "on": True}
                     for k in WIZARD_AGG_RULES if k in chosen]
        spec["agg_begreper"] = WIZARD_AGG_CONCEPTS in chosen
    else:
        spec["agg_begreper"] = bool(raw.get("agg_begreper"))
    if not isinstance(raw_rules, list):
        raise ValueError("Reglene for oppsummeringen må være en liste.")
    rules = []
    for entry in raw_rules:
        if not isinstance(entry, dict):
            raise ValueError("Hver regel må være et objekt med tekst.")
        text = (entry.get("text") or "").strip()
        if not text:
            continue
        if len(text) > 400:
            raise ValueError("En regel kan være høyst 400 tegn.")
        rules.append({"text": text, "on": entry.get("on", True) is not False})
    if len(rules) > MAX_WIZARD_RULES:
        raise ValueError(f"Høyst {MAX_WIZARD_RULES} regler for oppsummeringen.")
    spec["agg_rules"] = rules

    begreper = []
    for entry in (raw.get("begreper") or []):
        if not isinstance(entry, dict):
            continue
        term = (entry.get("term") or "").strip()
        definisjon = (entry.get("definisjon") or "").strip()
        if not term:
            continue
        if not definisjon:
            raise ValueError(f"Begrepet «{term}» mangler en definisjon.")
        begreper.append({"term": term, "definisjon": definisjon})
    if len(begreper) > MAX_WIZARD_FIELDS:
        raise ValueError(f"Høyst {MAX_WIZARD_FIELDS} sentrale begrep.")
    spec["begreper"] = begreper

    spec["doc_fields"] = _clean_spec_fields(raw.get("doc_fields"), "Felt per dokument")
    spec["doc_notes"] = _clean_spec_fields(raw.get("doc_notes"), "Vurderinger per dokument", required=False)
    spec["agg_item_fields"] = _clean_spec_fields(raw.get("agg_item_fields"), "Felt per funn i oppsummeringen")
    spec["agg_top_fields"] = _clean_spec_fields(raw.get("agg_top_fields"), "Felt på tvers i oppsummeringen", required=False)

    overlap = {f["key"] for f in spec["doc_fields"]} & {f["key"] for f in spec["doc_notes"]}
    if overlap:
        raise ValueError(
            f"«{sorted(overlap)[0]}» er både en liste og en vurdering per dokument — "
            "samme nøkkel kan bare brukes én gang i dokumentsvaret."
        )
    overlap = {f["key"] for f in spec["agg_item_fields"]} & {f["key"] for f in spec["agg_top_fields"]}
    if overlap:
        raise ValueError(
            f"«{sorted(overlap)[0]}» ligger både under det enkelte funnet og på tvers — "
            "samme nøkkel kan bare brukes én gang i oppsummeringen."
        )

    spec["item_label"] = (raw.get("item_label") or "").strip() or "Kort navn på funnet"
    spec["item_beskrivelse"] = (raw.get("item_beskrivelse") or "").strip() or "1-3 setninger"
    # What one entry in the synthesis is called, for «12 risikoområder» over the
    # result. Plural, lowercase.
    spec["items_label"] = (raw.get("items_label") or "").strip() or "funn"
    return spec


def _json_lines(fields: list[dict], *, list_valued: bool, indent: str) -> list[str]:
    """The declared fields written out as lines of a JSON example."""
    lines = []
    for f in fields:
        hint = f.get("beskrivelse") or f["label"].lower()
        value = f'["{hint}"]' if list_valued else f'"{hint}"'
        lines.append(f'{indent}"{f["key"]}": {value}')
    return lines


def _concepts_block(begreper: list[dict]) -> str:
    return (
        "Begrepsapparat du SKAL holde adskilt:\n"
        + "\n".join(f"- {b['term']}: {b['definisjon']}" for b in begreper)
    )


def _compose_wizard_prompts(spec: dict) -> dict:
    """The spec written out as the four prompts the workflow runs."""
    # ── Per document ──
    parts = []
    if spec["rolle"]:
        parts.append(spec["rolle"])
    parts.append(spec["oppdrag"])
    if spec["begreper"]:
        parts.append(_concepts_block(spec["begreper"]))
    if spec["svarstil"]:
        parts.append(spec["svarstil"])

    body = ['  "relevant": true']
    body += _json_lines(spec["doc_notes"], list_valued=False, indent="  ")
    body += _json_lines(spec["doc_fields"], list_valued=True, indent="  ")
    irrelevant = spec["irrelevant_regel"] or "Hvis dokumentet ikke er relevant"
    parts.append(
        "Svar KUN med gyldig JSON i dette formatet (ingen tekst utenfor JSON):\n"
        "{\n" + ",\n".join(body) + "\n}\n"
        + f'{irrelevant}, svar: {{"relevant": false}}.'
    )
    extract_system = "\n\n".join(parts)

    # ── Across documents ──
    # Same order as per document: who, what, how to merge, concepts, style.
    agg_parts = []
    if spec.get("agg_rolle"):
        agg_parts.append(spec["agg_rolle"])
    agg_parts.append(spec["agg_oppdrag"])
    rules = [r["text"] for r in (spec.get("agg_rules") or []) if r.get("on") and r.get("text")]
    if rules:
        agg_parts.append("Slik slår du sammen funnene:\n" + "\n".join(f"- {r}" for r in rules))
    if spec.get("agg_begreper") and spec["begreper"]:
        agg_parts.append(_concepts_block(spec["begreper"]))
    agg_style = spec["svarstil"] if spec.get("agg_svarstil_lik") else spec.get("agg_svarstil")
    if agg_style:
        agg_parts.append(agg_style)

    # Everything an author wrote is shown to the model, never substituted into.
    item_lines = [
        f'      "label": "{spec["item_label"]}"',
        f'      "beskrivelse": "{spec["item_beskrivelse"]}"',
    ]
    item_lines += _json_lines(spec["agg_item_fields"], list_valued=True, indent="      ")
    item_lines.append('      "sources": ["Tittel1", "Tittel2"]')

    top_lines = _json_lines(spec["agg_top_fields"], list_valued=True, indent="  ")
    top_lines.append(
        f'  "{WIZARD_ITEMS_KEY}": [\n    {{\n' + ",\n".join(item_lines) + "\n    }\n  ]"
    )

    aggregate_system = (
        _esc_braces("\n\n".join(agg_parts))
        + "\n\nSvar KUN med gyldig JSON i dette formatet (ingen tekst utenfor JSON):\n"
        + _esc_braces("{\n" + ",\n".join(top_lines) + "\n}")
    )

    return {
        "extract_system": extract_system,
        "extract_prompt": (
            "Spørsmål/fokus: {question}\n\n"
            "Dokumenttittel: {tittel}\n{context}\n\n"
            "Analyser dette dokumentet og svar med JSON som beskrevet."
        ),
        "aggregate_system": aggregate_system,
        "aggregate_prompt": (
            "Spørsmål/fokus: {question}\n"
            "Analyser per dokument fra {n_docs} dokumenter:\n{all_findings}\n"
            "Lag en syntese på tvers som beskrevet."
        ),
    }


def _wizard_config(spec: dict) -> dict:
    """The stored template: the composed prompts, the shape the renderers read,
    and the answers it was written from."""
    # The top field stands for the document where only one list fits, so the
    # order the author set is all it takes.
    doc_fields = [dict(f) for f in spec["doc_fields"]]
    return {
        **_compose_wizard_prompts(spec),
        "structured":      True,
        "doc_fields":      doc_fields,
        "doc_notes":       [dict(f) for f in spec["doc_notes"]],
        "agg_items_key":   WIZARD_ITEMS_KEY,
        "agg_items_label": spec["items_label"],
        "agg_item_fields": [dict(f) for f in spec["agg_item_fields"]],
        "agg_top_fields":  [dict(f) for f in spec["agg_top_fields"]],
        "wizard":          spec,
    }


_SUGGEST_QT_SYSTEM = (
    "Du hjelper til med å sette opp en ny analysemal for et verktøy som leser "
    "mange dokumenter og oppsummerer funn på tvers.\n\n"
    "Analysen skjer i to steg, og du skal skrive systeminstruksjonen for begge:\n"
    "1) «extract_system» — leser ETT dokument om gangen og trekker ut det som er "
    "relevant. Den skal be om en punktliste på norsk, ett konkret funn per punkt, "
    "og avslutte med: Hvis dokumentet ikke er relevant, svar: INGEN RELEVANTE FUNN.\n"
    "2) «aggregate_system» — får punktlistene fra alle dokumentene og slår dem "
    "sammen. Den MÅ kreve svar i nøyaktig dette formatet, med doble klammer:\n"
    '{{"items": [{{"label": "Kort navn", "description": "1-2 setninger", '
    '"sources": ["Dokumenttittel"]}}]}}\n\n'
    "Skriv instruksjonene på norsk, i imperativ, rettet mot modellen. Hold hver "
    "på 3-6 linjer. Ikke bruk andre klammeparenteser enn de i formatet over.\n\n"
    "Svar KUN med JSON:\n"
    '{{"extract_system": "...", "aggregate_system": "...", "default_question": "..."}}\n'
    "der default_question er et naturlig spørsmål malen kan kjøres med."
)


def _suggest_query_type(label: str, description: str) -> dict:
    from langchain_core.messages import SystemMessage, HumanMessage
    from aggregate_workflow import _parse_json_block

    prompt = (
        f"Navn på analysemalen: {label}\n"
        f"Beskrivelse av hva den skal finne: {description}\n\n"
        "Returner JSON-objektet med instruksjonene."
    )
    response = _extract_llm.invoke([
        SystemMessage(content=_SUGGEST_QT_SYSTEM),
        HumanMessage(content=prompt),
    ])
    parsed = _parse_json_block(response.content or "") or {}
    out = {}
    for k in ("extract_system", "aggregate_system", "default_question"):
        v = parsed.get(k)
        out[k] = v.strip() if isinstance(v, str) else ""
    if not out["extract_system"] or not out["aggregate_system"]:
        raise ValueError("Modellen returnerte ikke begge instruksjonene.")
    # The model is told to double its braces; make sure it actually did before
    # this text becomes a template someone runs.
    _check_aggregate_prompt(out["aggregate_system"])
    return out


def _query_type_locked(qt: str) -> str:
    """Why this analysemal can't be changed — empty when it can.

    Compiled templates are part of the product. A custom one moved to «innebygd»
    is part of the standard set the same way; moving it back is the way in.
    """
    if qt in QUERY_TYPES:
        return "Innebygde analysemaler kan ikke redigeres eller slettes."
    cfg = (_load_custom_query_types() or {}).get(qt)
    if isinstance(cfg, dict) and cfg.get("builtin"):
        return ("Malen er flyttet til de innebygde. Gjør den om til egen mal "
                "igjen for å endre eller slette den.")
    return ""


def _safe_qt_key(key: str) -> str:
    if not key or not re.fullmatch(r"[a-z0-9_]{2,40}", key):
        raise ValueError(
            f"Ugyldig nøkkel: {key!r}. Bruk 2-40 tegn: små bokstaver, tall og understrek."
        )
    if key in QUERY_TYPES:
        raise ValueError(f"«{key}» er en innebygd analysetype og kan ikke overskrives.")
    return key


# ── Per-index analysetyper (which query types an index exposes) ───────────────
_index_qt_lock = threading.Lock()


# ── Example questions per bank ────────────────────────────────────────────────
# The suggestions offered on an empty analysis screen. Stored as
# { index_name: [question, ...] }; a bank without an entry falls back to the
# client's generic set.
_examples_lock = threading.Lock()

MAX_EXAMPLES = 8
MAX_EXAMPLE_LEN = 300


def _load_example_questions() -> dict:
    if not os.path.isfile(EXAMPLES_STORE_PATH):
        return {}
    try:
        with open(EXAMPLES_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Could not read example questions at %s: %s", EXAMPLES_STORE_PATH, e)
        return {}


def _save_example_questions(data: dict) -> None:
    json_store.write_json(EXAMPLES_STORE_PATH, data)
    _mirror_settings_to_blob(EXAMPLES_STORE_PATH, EXAMPLES_BLOB_NAME)


_bank_labels_lock = threading.Lock()

MAX_BANK_LABEL_LEN = 80


def _load_bank_labels() -> dict:
    if not os.path.isfile(BANK_LABELS_STORE_PATH):
        return {}
    try:
        with open(BANK_LABELS_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Could not read bank labels at %s: %s", BANK_LABELS_STORE_PATH, e)
        return {}


def _save_bank_labels(data: dict) -> None:
    json_store.write_json(BANK_LABELS_STORE_PATH, data)
    _mirror_settings_to_blob(BANK_LABELS_STORE_PATH, BANK_LABELS_BLOB_NAME)


# ── Skills ────────────────────────────────────────────────────────────────────
# A skill is written as a Markdown file: optional front matter for its name,
# description and how many passages it reads, and the prompt as the body. The
# file is the unit people pass around, so it imports and exports whole.

_skills_lock = threading.Lock()

MAX_SKILL_PROMPT_LEN = 30000
DEFAULT_SKILL_TOP_K = 10
MAX_SKILL_TOP_K = 30


def _load_skills() -> dict:
    if not os.path.isfile(SKILLS_STORE_PATH):
        return {}
    try:
        with open(SKILLS_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Could not read skills at %s: %s", SKILLS_STORE_PATH, e)
        return {}


def _save_skills(data: dict) -> None:
    json_store.write_json(SKILLS_STORE_PATH, data)
    _mirror_settings_to_blob(SKILLS_STORE_PATH, SKILLS_BLOB_NAME)


def _parse_skill_markdown(text: str) -> dict:
    """A skill file → {label, description, top_k, prompt}.

    Front matter is simple `key: value` lines between two `---` lines; `name`
    and `label` both name the skill. Without front matter the first `# heading`
    names it and the whole file is the prompt."""
    text = (text or "").replace("\r\n", "\n").lstrip("﻿")
    meta, body = {}, text
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if m:
        body = m.group(2)
        for line in m.group(1).split("\n"):
            k, sep, v = line.partition(":")
            if sep:
                meta[k.strip().lower()] = v.strip().strip('"\'')
    out = {"prompt": body.strip()}
    label = meta.get("label") or meta.get("name") or ""
    if not label:
        h = re.search(r"^#\s+(.+)$", body, re.M)
        label = h.group(1).strip() if h else ""
    out["label"] = label
    out["description"] = meta.get("description", "")
    if meta.get("top_k"):
        out["top_k"] = meta["top_k"]
    if meta.get("dialog"):
        out["dialog"] = meta["dialog"]
    return out


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "ja", "yes", "1", "on")
    return bool(v)


def _clean_skill(raw: dict, existing: Optional[dict] = None) -> dict:
    """Validate a skill's fields, on top of what it already holds."""
    skill = dict(existing or {})
    for f in ("label", "description", "prompt"):
        if f in raw:
            v = raw.get(f)
            if not isinstance(v, str):
                raise ValueError(f"«{f}» må være tekst.")
            skill[f] = v.strip()
    if "top_k" in raw:
        try:
            top_k = int(raw.get("top_k"))
        except (TypeError, ValueError):
            raise ValueError("Antall tekstbiter må være et tall.")
        skill["top_k"] = max(1, min(MAX_SKILL_TOP_K, top_k))
    skill.setdefault("top_k", DEFAULT_SKILL_TOP_K)
    # A dialogbasert skill always runs as a samtale and may ask the user back.
    if "dialog" in raw:
        skill["dialog"] = _as_bool(raw.get("dialog"))
    skill.setdefault("dialog", False)
    if "banks" in raw:
        banks = raw.get("banks")
        if not isinstance(banks, list):
            raise ValueError("«banks» må være en liste.")
        skill["banks"] = sorted({b for b in banks if isinstance(b, str) and b})
    skill.setdefault("banks", [])
    skill.setdefault("description", "")

    if not skill.get("label"):
        raise ValueError("Skillen mangler et navn.")
    if not skill.get("prompt"):
        raise ValueError("Skillen mangler en prompt.")
    if len(skill["prompt"]) > MAX_SKILL_PROMPT_LEN:
        raise ValueError(f"Prompten kan være høyst {MAX_SKILL_PROMPT_LEN} tegn.")
    return skill


def _skill_key_from(label: str, taken) -> str:
    """A key suggested from the name, the way the veiviser makes field keys."""
    base = (label or "").lower()
    for a, b in (("æ", "ae"), ("ø", "o"), ("å", "a")):
        base = base.replace(a, b)
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")[:36] or "skill"
    if len(base) < 2:
        base = "skill"
    key, n = base, 2
    while key in taken:
        key = f"{base}_{n}"
        n += 1
    return key


# Appended to every skill's own prompt: the passages are all it has seen, so it
# has to say where each claim comes from and say so when they fall short.
_SKILL_GROUNDING = """

KILDEGRUNNLAG FOR DETTE SVARET
Du får utdrag fra dokumentbanken, nummerert [1], [2] osv. De er det eneste kunnskapsgrunnlaget du har tilgang til i dette svaret.
- Bygg svaret på utdragene. Vis til kilden med nummeret i hakeparentes, f.eks. [2], rett etter det den støtter.
- Ikke oppgi titler, sidetall, lenker eller sitater som ikke står i utdragene. Lenker til kildene legges på automatisk.
- Hvis utdragene ikke er nok til å svare, eller bare dekker deler av spørsmålet, si det tydelig.

FORM PÅ SVARET
Skriv i Markdown, og gjør svaret lett å lese på et blikk:
- Start med et kort, direkte svar på én til to setninger, uten overskrift over.
- Sammenligner du to eller flere ting, bruk en Markdown-tabell: én kolonne per ting, én rad per forhold, korte celler. Kildehenvisningene [n] står i cellene.
- Ellers: korte avsnitt. Bruk punktlister bare for reelle oppramsinger, og ikke underpunkter.
- Bruk få overskrifter (##), og bare når svaret har flere tydelige deler. Ikke nummerer overskriftene.
- Bruk fet skrift sparsomt, ikke på navn og begreper som går igjen.
- Hold svaret kort: ta med det som besvarer spørsmålet, ikke alt utdragene inneholder.

HTML-SIDE
Bare når brukeren uttrykkelig ber om en HTML-side, en nettside, et dashbord, en interaktiv oversikt eller lignende, gjelder dette i stedet for formreglene over:
- Lever ett komplett, selvstendig HTML-dokument i én kodeblokk som starter med ```html og slutter med ```.
- Legg all CSS og JavaScript inn i dokumentet. Ikke bruk eksterne ressurser: ingen CDN-er, skrifter, bilder eller kall til nettet — siden vises uten nettilgang.
- Gjør siden lesbar på både smal og bred skjerm, og behold kildehenvisningene [n] i teksten.
- Skriv høyst én kort setning utenfor kodeblokken."""

# Appended in samtalemodus: earlier answers cited passages the model no longer sees.
_SKILL_CHAT_NOTE = """

SAMTALE
Dette er en samtale. De tidligere spørsmålene og svarene er med som sammenheng, slik at du kan forstå oppfølgingsspørsmål.
- Utdragene i siste melding er hentet på nytt for det siste spørsmålet. Henvis bare til dem med [n].
- Ikke gjenta tidligere svar; svar på det som spørres om nå, og bygg videre på samtalen der det passer."""

# Appended for a dialogbasert skill, from the first turn on.
_SKILL_DIALOG_NOTE = """

DIALOG
Du fører en dialog med brukeren, og kan stille spørsmål tilbake.
- Hvis spørsmålet er uklart, for vidt, eller kan forstås på flere måter som ville gitt ulike svar: still ett til tre korte, konkrete oppklarende spørsmål i stedet for å gjette. Gi da ikke et fullt svar i samme melding.
- Hvis et godt svar avhenger av opplysninger bare brukeren har (f.eks. hvem det gjelder, alder, rolle, tidsrom, hvilken løsning eller situasjon), og de ikke er oppgitt: spør etter akkurat de opplysningene før du svarer. Er det bare en mindre del som avhenger av dem, svar på resten og spør om det som mangler til slutt.
- Er spørsmålet klart nok, svar direkte. Ikke spør om noe som allerede fremgår av samtalen, og ikke spør mer enn nødvendig.
- Når brukeren svarer på et spørsmål du har stilt, bruk svaret sammen med det opprinnelige spørsmålet og svar på saken.
- Hvis søket ikke ga noen utdrag, si det kort og spør hva brukeren er ute etter, eller foreslå hvordan spørsmålet kan presiseres.
- Etter et svar kan du, når det er naturlig, avslutte med ett kort forslag til hva brukeren kan spørre videre om."""

_SKILL_CONDENSE_PROMPT = """Du gjør om et oppfølgingsspørsmål i en samtale til ett selvstendig søk i en dokumentbank.
Skriv spørsmålet om slik at det kan forstås uten samtalen: sett inn hva «det», «dette», «de» osv. viser til.
Hvis den siste meldingen er et svar på et oppklarende spørsmål fra assistenten, lag søket av det opprinnelige spørsmålet presisert med svaret.
Hvis spørsmålet allerede står på egne ben, skriv det uendret.
Svar bare med søket, på samme språk som spørsmålet, uten forklaring."""

SKILL_HISTORY_TURNS = 6          # earlier turns sent to the model
SKILL_HISTORY_ANSWER_CHARS = 3000
SKILL_HISTORY_HTML_CHARS = 60000
# One or more [n] in a row, not directly after a name or bracket (that is indexing).
_HTML_CITE = re.compile(r"(?<![\w\])])\s*(?:\[\d+(?:\s*[,–-]\s*\d+)*\])+")


def _skill_history(raw) -> list:
    """The earlier turns of a skill conversation, cleaned: the last few, cut to
    size, with their [n] markers removed — those pointed at passages from an
    earlier search, which would clash with the numbering of this one."""
    turns = []
    for t in (raw if isinstance(raw, list) else [])[-SKILL_HISTORY_TURNS:]:
        if not isinstance(t, dict):
            continue
        q = str(t.get("question") or "").strip()[:1000]
        a = str(t.get("answer") or "")
        if re.search(r"```html|<html[\s>]|<!doctype html", a, re.I):
            # An HTML page is kept whole, so "gjør tabellen smalere" has the page
            # to change. Its scripts are left alone, and so is anything that
            # reads as code (items[0]) rather than a citation.
            parts = re.split(r"(<script\b[\s\S]*?</script>)", a, flags=re.I)
            a = "".join(p if i % 2 else _HTML_CITE.sub("", p) for i, p in enumerate(parts))
            limit = SKILL_HISTORY_HTML_CHARS
        else:
            a = re.sub(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]", "", a)
            limit = SKILL_HISTORY_ANSWER_CHARS
        a = a.strip()
        if q and a:
            turns.append((q, a[:limit]))
    return turns


def _load_index_query_types() -> dict:
    if not os.path.isfile(INDEX_QT_STORE_PATH):
        return {}
    try:
        with open(INDEX_QT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Could not read index query types at %s: %s", INDEX_QT_STORE_PATH, e)
        return {}


def _save_index_query_types(data: dict) -> None:
    json_store.write_json(INDEX_QT_STORE_PATH, data)
    _mirror_settings_to_blob(INDEX_QT_STORE_PATH, INDEX_QT_BLOB_NAME)


def _clean_query_type_keys(keys) -> list:
    """Keep only known query-type keys, de-duplicated and in catalogue order.

    Custom types count as known — a bank pinned to one at creation time would
    otherwise silently lose it and fall back to the defaults."""
    if not isinstance(keys, list):
        return []
    wanted = {k for k in keys if isinstance(k, str)}
    return [qt for qt in _effective_query_types() if qt in wanted]


def _effective_query_types() -> dict:
    """Built-in QUERY_TYPES with persisted overrides applied to the editable fields."""
    overrides = _load_prompt_overrides()
    effective = {}
    for qt, cfg in QUERY_TYPES.items():
        merged = dict(cfg)
        ov = overrides.get(qt) or {}
        for field in EDITABLE_PROMPT_FIELDS:
            v = ov.get(field)
            if isinstance(v, str) and v.strip():
                merged[field] = v
        effective[qt] = merged

    # Custom types last, and never over a built-in: a stored key that shadowed
    # one would silently change an analysis people rely on.
    for qt, cfg in (_load_custom_query_types() or {}).items():
        if qt in effective or not isinstance(cfg, dict):
            continue
        merged = dict(cfg)
        # One key for every custom type, structured or not — what the items hold
        # is declared in the type's own fields, not signalled by where they sit.
        merged["output_key"] = "findings"
        merged["custom"] = True
        merged.setdefault("default_question", "")
        effective[qt] = merged
    return effective


def _effective_cfg(query_type: str) -> dict:
    eff = _effective_query_types()
    return eff.get(query_type) or eff.get("free")


# /document/file is the same file as /admin/file, for the source links in an
# analysis: those are read by everyone who runs one, not only by admins.
@app.get("/admin/file")
@app.get("/document/file")
async def admin_get_file():
    """Return a document stored for a bank, for viewing or downloading.

    The path never comes from the caller: the entry is looked up by its key in
    the bank, and the resolved file is required to sit inside DATA_DIR. A
    crafted filnavn in the store therefore can't reach outside it either.
    """
    name = request.args.get("index_name", "")
    key = request.args.get("key", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not key:
        return jsonify({"error": "Missing 'key' query param"}), 400

    data = await _read_doc_store()
    entries = list(data.get(name) or [])
    entry = next((e for e in entries if _entry_admin_key(e) == key), None)
    if entry is None:
        return jsonify({"error": f"Fant ingen oppføring med nøkkel '{key}'"}), 404
    if entry.get("url") and not entry.get("filnavn"):
        # Nothing stored on our side — the source is the web page itself.
        return jsonify({"error": "Denne oppføringen er en nettside, ikke en lagret fil.",
                        "url": entry["url"]}), 409

    from utils.create_lab_vectorindex.ingest_pdfs import _resolve_source_path
    try:
        path = _resolve_source_path(entry.get("filnavn", ""), data_dir=DATA_DIR, index_name=name)
    except Exception as e:
        logging.warning("Could not resolve %s: %s", entry.get("filnavn"), e)
        return jsonify({"error": "Kunne ikke finne filen på serveren."}), 404

    real = os.path.realpath(str(path))
    root = os.path.realpath(DATA_DIR)
    # Outside DATA_DIR and missing get the same 404, so the endpoint can't be
    # used to probe which files exist elsewhere on the server.
    inside = real == root or real.startswith(root + os.sep)
    if not inside:
        logging.error("Refusing to serve %s — outside DATA_DIR", real)
    if not inside or not os.path.isfile(real):
        return jsonify({"error": "Filen finnes ikke på serveren lenger."}), 404

    import mimetypes
    filename = os.path.basename(real)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    # Inline by default so a PDF opens in the browser; ?download=1 saves it.
    as_attachment = str(request.args.get("download", "")).lower() in ("1", "true", "yes")
    return await send_file(real, mimetype=mime, as_attachment=as_attachment,
                           attachment_filename=filename)


@app.get("/admin/reports")
async def admin_list_all_reports():
    """List every unique report across all indexes, so a new index can be seeded
    from existing ones. Deduped by url or filename; records which indexes use it."""
    data = await _read_doc_store()
    if not isinstance(data, dict):
        return jsonify({"reports": []})
    seen: dict = {}
    for idx, entries in data.items():
        for e in entries or []:
            if not isinstance(e, dict):
                continue
            key = e.get("url") or os.path.basename((e.get("filnavn") or "").replace("\\", "/"))
            if not key:
                continue
            if key in seen:
                seen[key]["indexes"].append(idx)
            else:
                seen[key] = {
                    "key":     key,
                    "tittel":  e.get("tittel") or "",
                    "kind":    "url" if e.get("url") else "file",
                    "entry":   e,
                    "indexes": [idx],
                }
    reports = sorted(seen.values(), key=lambda r: (r["tittel"] or r["key"]).lower())
    return jsonify({"reports": reports})


@app.get("/admin/fetch-url")
async def admin_fetch_url():
    """Download a PDF/PPTX from `url` server-side and stream the bytes back, so the
    admin UI can turn a pasted document URL into a selectable file. The browser can't
    fetch most external documents itself (no CORS header), but the server can. Sources
    that 403 the server (e.g. some WAF-fronted sites) still fail — those need the manual
    download path, which this endpoint surfaces as an error the UI can show."""
    url = (request.args.get("url") or "").strip()
    if not url:
        return jsonify({"error": "url er påkrevd"}), 400
    if not re.match(r"^https?://", url, re.IGNORECASE):
        return jsonify({"error": "Bare http- og https-URL-er støttes"}), 400

    import requests
    from utils.create_lab_vectorindex.fetch_url_to_index import _BROWSER_HEADERS, _derive_filename

    def _download():
        # SSRF-guarded: rejects internal/metadata targets, validates each redirect
        # hop, and caps the response size.
        r = net_guard.safe_get(url, headers=_BROWSER_HEADERS, timeout=120,
                               max_bytes=FETCH_URL_MAX_BYTES)
        r.raise_for_status()
        return r.content, (r.headers.get("Content-Type") or "").lower()

    loop = asyncio.get_event_loop()
    try:
        content, content_type = await loop.run_in_executor(None, _download)
    except net_guard.SSRFError as e:
        # Blocked target or oversized body — a bad request, not an upstream failure.
        # The detail (which may name an internal IP) goes to the log only.
        logging.warning("[/admin/fetch-url] rejected %r: %s", url, e)
        return jsonify({"error": net_guard.PUBLIC_MESSAGE}), 400
    except requests.HTTPError as e:
        # Upstream refused us (typically WAF 401/403/429). The browser can't fetch
        # it either, so flag it so the UI can surface the manual download steps.
        status = getattr(e.response, "status_code", 0) or 0
        blocked = status in (401, 403, 429)
        return jsonify({"error": "Nedlasting feilet.", "blocked": blocked,
                        "upstream_status": status}), (403 if blocked else 502)
    except Exception as e:  # connection/timeout/invalid URL etc.
        logging.warning("[/admin/fetch-url] download failed for %r: %s", url, e)
        return jsonify({"error": "Nedlasting feilet."}), 502

    fname = _derive_filename(url, content_type)
    if not fname.lower().endswith((".pdf", ".pptx", ".ppt")):
        return jsonify({
            "error": (f"Ikke en PDF/PPTX (Content-Type: {content_type or 'ukjent'}). "
                      "Denne funksjonen håndterer kun dokumentfiler, ikke HTML-sider.")
        }), 415

    resp = Response(content, content_type=content_type or "application/pdf")
    resp.headers["Content-Disposition"] = f'attachment; filename="{fname}"'
    return resp


# ── LLM-assisted metadata extraction ──────────────────────────────────────────

_DERIVE_META_SYSTEM = (
    "Du er en bibliotekar som leser norske rapporter og presentasjoner og trekker ut "
    "strukturerte metadata. Svar KUN med ett gyldig JSON-objekt — ingen forklaring, "
    "ingen kodeblokk. Skriv på norsk. Sett et felt til null hvis det ikke kan utledes "
    "trygt fra teksten (ikke gjett).\n\n"
    "JSON-felter:\n"
    "- tittel: dokumentets tittel.\n"
    "- segment: kort tematisk segment/kategori (f.eks. \"Psykisk helse\", \"Kriminalitet\").\n"
    "- publisert_av: utgiver, organisasjon eller forfatter som står bak.\n"
    "- publisert_arstall: utgivelsesår som heltall (f.eks. 2024), ellers null.\n"
    "- type_kilde: type kilde, f.eks. \"Forskningsrapport\", \"Brukerundersøkelse\", "
    "\"Veileder\", \"Statistikk\", \"Nettartikkel\", \"Presentasjon\".\n"
    "- malgruppe: målgruppen dokumentet handler om eller retter seg mot, hvis relevant, ellers null.\n"
    "- antall_deltakere: KUN hvis dokumentet er en bruker-/spørreundersøkelse eller studie med "
    "et oppgitt antall deltakere/respondenter — oppgi tallet (som tekst). Ellers null.\n"
    "- oppsummering: en kort, dekkende oppsummering på 3-6 setninger."
)

_DERIVE_META_KEYS = (
    "tittel", "segment", "publisert_av", "publisert_arstall",
    "type_kilde", "malgruppe", "antall_deltakere", "oppsummering",
)


def _derive_metadata_from_file(tmp_path: str, fname: str, max_chars: int = 20000) -> dict:
    """Extract text from a PDF/PPTX/DOCX on disk and ask the LLM for structured
    metadata. Returns a dict limited to the known metadata keys."""
    from pathlib import Path
    from langchain_core.messages import SystemMessage, HumanMessage
    from llama_index.readers.file import PDFReader, PptxReader
    from aggregate_workflow import _parse_json_block
    from utils.create_lab_vectorindex.ingest_pdfs import docx_full_text

    suffix = os.path.splitext(fname)[1].lower()
    if suffix == ".doc":
        raise ValueError(
            "Gammelt Word-format (.doc) støttes ikke. Lagre dokumentet som .docx."
        )
    if suffix == ".docx":
        # python-docx, matching the ingest path (avoids the docx2txt reader).
        text = docx_full_text(tmp_path)
    else:
        reader = PptxReader() if suffix in (".pptx", ".ppt") else PDFReader()
        pages = reader.load_data(file=Path(tmp_path))
        text = "\n\n".join((getattr(p, "text", "") or "") for p in pages).strip()
    if not text:
        raise ValueError("Fant ingen tekst i dokumentet (kan være skannet/bilde-PDF).")
    text = text[:max_chars]

    prompt = (
        f"Filnavn: {fname}\n\n"
        f"Dokumenttekst (kan være avkortet):\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Returner JSON-objektet med metadata."
    )
    response = _extract_llm.invoke([
        SystemMessage(content=_DERIVE_META_SYSTEM),
        HumanMessage(content=prompt),
    ])
    parsed = _parse_json_block(response.content or "")

    out = {}
    for k in _DERIVE_META_KEYS:
        v = parsed.get(k)
        if v is None:
            continue
        if k == "publisert_arstall":
            try:
                out[k] = int(str(v).strip())
            except (TypeError, ValueError):
                pass
        else:
            s = str(v).strip()
            if s:
                out[k] = s
    return out


def _derive_metadata_from_entry(entry: dict, index_name: str, max_chars: int = 20000) -> dict:
    """Derive metadata for an already-stored entry (file or URL) by loading it
    through the same reader path used during ingestion."""
    from langchain_core.messages import SystemMessage, HumanMessage
    from aggregate_workflow import _parse_json_block
    from utils.create_lab_vectorindex.ingest_pdfs import load_entry_as_documents

    pages = load_entry_as_documents(entry, data_dir=DATA_DIR, index_name=index_name)
    text = "\n\n".join((getattr(p, "text", "") or "") for p in pages).strip()
    if not text:
        raise ValueError("Fant ingen tekst i dokumentet (kan være skannet/bilde-PDF).")
    text = text[:max_chars]

    fname = os.path.basename((entry.get("filnavn") or entry.get("url") or "").replace("\\", "/"))
    prompt = (
        f"Filnavn: {fname}\n\n"
        f"Dokumenttekst (kan være avkortet):\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Returner JSON-objektet med metadata."
    )
    response = _extract_llm.invoke([
        SystemMessage(content=_DERIVE_META_SYSTEM),
        HumanMessage(content=prompt),
    ])
    parsed = _parse_json_block(response.content or "")

    out = {}
    for k in _DERIVE_META_KEYS:
        v = parsed.get(k)
        if v is None:
            continue
        if k == "publisert_arstall":
            try:
                out[k] = int(str(v).strip())
            except (TypeError, ValueError):
                pass
        else:
            s = str(v).strip()
            if s:
                out[k] = s
    return out


@app.post("/admin/derive-metadata")
async def admin_derive_metadata():
    """Use the LLM to derive metadata the admin form can pre-fill (tittel, segment,
    publisert_av, årstall, type_kilde, målgruppe, antall_deltakere, oppsummering).

    Two input modes:
      - multipart with 'file'   → derive from the uploaded document
      - JSON {index_name, key}  → derive from an already-stored entry
    Returns {ok, metadata:{...}}."""
    content_type = (request.content_type or "").lower()
    loop = asyncio.get_event_loop()

    # Mode B: derive from a stored entry referenced by key (used when editing).
    if not content_type.startswith("multipart/"):
        body = await request.get_json(silent=True) or {}
        index_name = (body.get("index_name") or "").strip()
        key = (body.get("key") or "").strip()
        if not index_name or not key:
            return jsonify({"error": "Forventet 'file' (multipart) eller {index_name, key} (JSON)"}), 400
        data = await _read_doc_store()
        entries = list(data.get(index_name, []))
        entry = next((e for e in entries if _entry_admin_key(e) == key), None)
        if entry is None:
            return jsonify({"error": f"Fant ingen oppføring med nøkkel '{key}'"}), 404
        try:
            meta = await loop.run_in_executor(None, _derive_metadata_from_entry, entry, index_name)
        except Exception as e:
            logging.warning("derive-metadata (entry) failed for %s: %s", key, e, exc_info=True)
            return jsonify({"error": "Kunne ikke avlede metadata."}), 502
        return jsonify({"ok": True, "metadata": meta})

    # Mode A: derive from an uploaded file (used when adding a new report).
    files = await request.files
    uploaded = files.get("file")
    if not uploaded:
        return jsonify({"error": "Mangler 'file' i forespørselen"}), 400
    try:
        fname = _safe_filename(uploaded.filename or "")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not fname.lower().endswith((".pdf", ".pptx", ".ppt", ".docx")):
        return jsonify({"error": "Bare PDF, PPTX og DOCX støttes for metadata-avledning"}), 415

    import tempfile
    suffix = os.path.splitext(fname)[1].lower()
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        await uploaded.save(tmp_path)
        meta = await loop.run_in_executor(None, _derive_metadata_from_file, tmp_path, fname)
    except Exception as e:
        logging.warning("derive-metadata failed for %s: %s", fname, e, exc_info=True)
        return jsonify({"error": "Kunne ikke avlede metadata."}), 502
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return jsonify({"ok": True, "metadata": meta})


@app.get("/admin/example-questions")
async def admin_example_questions():
    """Per-bank example questions as {index_name: [question, ...]}.
    Banks without an entry use the client's generic set."""
    with _examples_lock:
        return jsonify(_load_example_questions())


@app.put("/admin/example-questions/<index_name>")
async def admin_set_example_questions(index_name):
    """Replace a bank's example questions.

    An empty list clears the entry, which puts the bank back on the generic
    set — that is how you undo a customisation, not an error."""
    try:
        _safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    known = await _read_doc_store()
    if index_name not in known:
        return jsonify({"error": f"Ukjent dokumentbank: {index_name}"}), 404

    body = await request.get_json(force=True) or {}
    raw = body.get("questions")
    if not isinstance(raw, list):
        return jsonify({"error": "Forventet 'questions' som liste"}), 400

    questions = []
    for q in raw:
        if not isinstance(q, str):
            continue
        q = " ".join(q.split())          # collapse stray whitespace and newlines
        if q and q not in questions:
            questions.append(q[:MAX_EXAMPLE_LEN])
    questions = questions[:MAX_EXAMPLES]

    with _examples_lock:
        data = _load_example_questions()
        if questions:
            data[index_name] = questions
        else:
            data.pop(index_name, None)
        _save_example_questions(data)

    return jsonify({"ok": True, "index_name": index_name,
                    "questions": questions, "using_defaults": not questions})


# Not under /admin: everyone who picks a bank sees its name.
@app.get("/bank-labels")
async def bank_labels():
    """Display names as {index_name: label}. A bank without one shows its key."""
    with _bank_labels_lock:
        return jsonify(_load_bank_labels())


@app.put("/admin/bank-labels/<index_name>")
async def admin_set_bank_label(index_name):
    """Rename a bank as it is shown. An empty label goes back to the key."""
    try:
        _safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    known = await _read_doc_store()
    if index_name not in known:
        return jsonify({"error": f"Ukjent dokumentbank: {index_name}"}), 404

    body = await request.get_json(force=True) or {}
    label = body.get("label")
    if not isinstance(label, str):
        return jsonify({"error": "Forventet 'label' som tekst"}), 400
    label = " ".join(label.split())
    if len(label) > MAX_BANK_LABEL_LEN:
        return jsonify({"error": f"Navnet kan være høyst {MAX_BANK_LABEL_LEN} tegn."}), 400

    with _bank_labels_lock:
        data = _load_bank_labels()
        taken = {v.casefold() for k, v in data.items() if k != index_name}
        taken |= {k.casefold() for k in known if k != index_name}
        if label and label.casefold() in taken:
            return jsonify({"error": f"«{label}» er allerede navnet på en annen dokumentbank."}), 409
        if label and label != index_name:
            data[index_name] = label
        else:
            data.pop(index_name, None)
        _save_bank_labels(data)

    return jsonify({"ok": True, "index_name": index_name, "label": label or index_name})


@app.get("/skills")
async def list_bank_skills():
    """The skills one bank offers, without their prompts."""
    name = request.args.get("index_name", "")
    with _skills_lock:
        skills = _load_skills()
    out = [
        {"key": k, "label": s.get("label") or k, "description": s.get("description", ""),
         "dialog": bool(s.get("dialog"))}
        for k, s in skills.items() if name in (s.get("banks") or [])
    ]
    out.sort(key=lambda s: s["label"].casefold())
    return jsonify(out)


@app.get("/admin/skills")
async def admin_list_skills():
    """Every skill, in full."""
    with _skills_lock:
        skills = _load_skills()
    out = [{"key": k, **s} for k, s in skills.items()]
    out.sort(key=lambda s: (s.get("label") or s["key"]).casefold())
    return jsonify({"skills": out})


@app.post("/admin/skills")
async def admin_create_skill():
    """Create a skill from its fields, or from a Markdown file's text in
    `markdown`. Fields sent alongside the file win over its front matter."""
    body = await request.get_json(force=True) or {}
    raw = {}
    if isinstance(body.get("markdown"), str):
        raw.update(_parse_skill_markdown(body["markdown"]))
    for f in ("label", "description", "prompt", "top_k", "dialog", "banks"):
        if body.get(f) not in (None, ""):
            raw[f] = body[f]
    try:
        skill = _clean_skill(raw)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    with _skills_lock:
        skills = _load_skills()
        key = (body.get("key") or "").strip().lower()
        if key:
            if not re.fullmatch(r"[a-z0-9_]{2,40}", key):
                return jsonify({"error": "Ugyldig nøkkel. Bruk 2-40 tegn: små bokstaver, tall og understrek."}), 400
            if key in skills:
                return jsonify({"error": f"Skillen «{key}» finnes allerede."}), 409
        else:
            key = _skill_key_from(skill["label"], skills)
        skills[key] = skill
        _save_skills(skills)
    return jsonify({"ok": True, "key": key, "skill": {"key": key, **skill}})


@app.put("/admin/skills/<key>")
async def admin_update_skill(key):
    """Change a skill's fields; a Markdown file in `markdown` replaces the text
    fields it carries. Banks are kept unless sent."""
    body = await request.get_json(force=True) or {}
    raw = {}
    if isinstance(body.get("markdown"), str):
        raw.update({k: v for k, v in _parse_skill_markdown(body["markdown"]).items() if v})
    for f in ("label", "description", "prompt", "top_k", "dialog", "banks"):
        if f in body:
            raw[f] = body[f]
    with _skills_lock:
        skills = _load_skills()
        if key not in skills:
            return jsonify({"error": f"Ukjent skill: {key}"}), 404
        try:
            skills[key] = _clean_skill(raw, skills[key])
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        _save_skills(skills)
        skill = skills[key]
    return jsonify({"ok": True, "key": key, "skill": {"key": key, **skill}})


@app.delete("/admin/skills/<key>")
async def admin_delete_skill(key):
    with _skills_lock:
        skills = _load_skills()
        if skills.pop(key, None) is None:
            return jsonify({"error": f"Ukjent skill: {key}"}), 404
        _save_skills(skills)
    return jsonify({"ok": True, "key": key})


@app.put("/admin/index-skills/<index_name>")
async def admin_set_index_skills(index_name):
    """Set which skills a bank offers — the bank is added to or dropped from
    each skill's own list."""
    try:
        _safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    body = await request.get_json(force=True) or {}
    wanted = body.get("skills")
    if not isinstance(wanted, list):
        return jsonify({"error": "Forventet 'skills' som liste"}), 400
    wanted = {k for k in wanted if isinstance(k, str)}
    with _skills_lock:
        skills = _load_skills()
        for k, s in skills.items():
            banks = set(s.get("banks") or [])
            if k in wanted:
                banks.add(index_name)
            else:
                banks.discard(index_name)
            s["banks"] = sorted(banks)
        _save_skills(skills)
        on = sorted(k for k in wanted if k in skills)
    return jsonify({"ok": True, "index_name": index_name, "skills": on})


@app.get("/admin/index-query-types")
async def admin_index_query_types():
    """Return the per-index list of enabled analysetyper as {index_name: [keys]}.
    Indexes without an entry use the client's built-in per-type defaults."""
    with _index_qt_lock:
        return jsonify(_load_index_query_types())


@app.put("/admin/index-query-types/<index_name>")
async def admin_set_index_query_types(index_name):
    """Set which analysetyper a bank offers.

    An empty list clears the entry, which puts the bank back on each type's own
    default rule — that is a real state, not an error, so it is how you undo a
    pinned selection."""
    try:
        _safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    known = await _read_doc_store()
    if index_name not in known:
        return jsonify({"error": f"Ukjent dokumentbank: {index_name}"}), 404

    body = await request.get_json(force=True) or {}
    raw = body.get("query_types")
    if not isinstance(raw, list):
        return jsonify({"error": "Forventet 'query_types' som liste"}), 400

    # Drop anything that no longer exists rather than pinning a dead key.
    available = set(_effective_query_types().keys())
    keys, unknown = [], []
    for k in raw:
        if not isinstance(k, str):
            continue
        if k in available:
            if k not in keys:
                keys.append(k)
        else:
            unknown.append(k)

    with _index_qt_lock:
        qt_map = _load_index_query_types()
        if keys:
            qt_map[index_name] = keys
        else:
            qt_map.pop(index_name, None)
        _save_index_query_types(qt_map)

    return jsonify({"ok": True, "index_name": index_name,
                    "query_types": keys, "ignored": unknown,
                    "using_defaults": not keys})


@app.post("/admin/indexes")
async def admin_create_index():
    """Create a new index in document_store.json. `name` is required (query or body).
    Optional body `entries`: a list of existing report entries to seed the index with
    (the same source files are shared on disk; the new index still needs a reindex).
    Optional body `query_types`: a list of analysetype keys to expose for this index;
    unknown keys are dropped, and an empty/absent list leaves the index on defaults."""
    name = request.args.get("name", "") or ""
    body = await request.get_json(silent=True) or {}
    if not name:
        name = body.get("name", "")
    seed = body.get("entries") if isinstance(body, dict) else None
    qt_keys = _clean_query_type_keys(body.get("query_types") if isinstance(body, dict) else None)
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    cleaned = []
    if isinstance(seed, list):
        seen = set()
        for e in seed:
            if not isinstance(e, dict):
                continue
            k = e.get("url") or e.get("filnavn")
            if not k or k in seen:
                continue
            seen.add(k)
            cleaned.append(e)

    # Seeded URL entries are materialized by a background job, which counts
    # as a build of the bank: claim its slot (and respect the cap) before the
    # bank exists, so the claim can't race another start.
    materialize_job_id = None
    if any(isinstance(e, dict) and e.get("url") for e in cleaned):
        if name in _active_builds:
            return _build_running(name, f"«{name}» er opptatt. Prøv igjen om litt.")
        if len(_active_builds) >= MAX_CONCURRENT_BUILDS:
            return _too_busy("byggejobber")
        materialize_job_id = str(uuid.uuid4())
        _active_builds[name] = materialize_job_id
        _reindex_jobs[materialize_job_id] = {
            "status": "running", "events": [], "index_name": name, "mode": "materialize",
        }

    def _create(data):
        if name in data:
            return False, False
        data[name] = cleaned
        return True, True
    created = False
    try:
        created = await _update_doc_store(_create)
    finally:
        if not created and materialize_job_id:
            _active_builds.pop(name, None)
            _reindex_jobs.pop(materialize_job_id, None)
    if not created:
        return jsonify({"error": f"Index '{name}' already exists"}), 409

    if qt_keys:
        def _pin_query_types():
            with _index_qt_lock:
                qt_map = _load_index_query_types()
                qt_map[name] = qt_keys
                _save_index_query_types(qt_map)
        await asyncio.to_thread(_pin_query_types)

    # Seeded URL entries reference live URLs only — materialize them into
    # data/<name>/ as real PDFs so the new index is self-contained (survives the
    # source URL later going 403). Runs as a background job the client can poll.
    if materialize_job_id:
        loop = asyncio.get_event_loop()
        # The bounded build executor, not the default one that to_thread uses.
        loop.run_in_executor(_build_executor, _run_materialize_job, materialize_job_id, name, loop)

    return jsonify({"ok": True, "name": name, "count": len(cleaned),
                    "query_types": qt_keys, "materialize_job_id": materialize_job_id})


def _referenced_real_paths(store: dict) -> set[str]:
    """Real paths of every file an entry in `store` points at."""
    from utils.create_lab_vectorindex.ingest_pdfs import _resolve_source_path
    out = set()
    for bank, entries in store.items():
        for e in entries if isinstance(entries, list) else []:
            if isinstance(e, dict) and e.get("filnavn"):
                p = _resolve_source_path(e["filnavn"], data_dir=DATA_DIR, index_name=bank)
                out.add(os.path.realpath(str(p)))
    return out


def _delete_unreferenced_files(files_dir: str, keep: set[str]) -> list[str]:
    """Delete everything under `files_dir` except the files in `keep` (real
    paths). Returns the kept files relative to `files_dir` ("/"-separated);
    the directory itself is removed when nothing is kept."""
    import shutil
    kept = []
    for root, _dirs, files in os.walk(files_dir):
        for f in files:
            path = os.path.join(root, f)
            if os.path.realpath(path) in keep:
                kept.append(os.path.relpath(path, files_dir).replace(os.sep, "/"))
    if not kept:
        shutil.rmtree(files_dir)
        return kept
    for root, _dirs, files in os.walk(files_dir, topdown=False):
        for f in files:
            path = os.path.join(root, f)
            if os.path.realpath(path) not in keep:
                os.remove(path)
        if root != files_dir and not os.listdir(root):
            os.rmdir(root)
    return kept


def _delete_bank_files_and_settings(name: str, entry_count: int, still_used: set) -> dict:
    """The blocking half of DELETE /admin/indexes, run in a worker thread."""
    import shutil
    removed = {"entries": entry_count, "index_dir": False, "data_dir": False, "blobs": 0,
               "kept_files": 0}

    # Built index + ingest manifest
    persist_dir = os.path.join(INDEX_STORAGE, name)
    if os.path.isdir(persist_dir):
        try:
            shutil.rmtree(persist_dir)
            removed["index_dir"] = True
        except Exception as e:
            logging.error("Could not delete index dir %s: %s", persist_dir, e)

    # Uploaded source files, except those another bank still references
    files_dir = os.path.join(DATA_DIR, name)
    kept: list[str] = []
    if os.path.isdir(files_dir):
        try:
            kept = _delete_unreferenced_files(files_dir, still_used)
            removed["data_dir"] = not kept
            removed["kept_files"] = len(kept)
        except Exception as e:
            logging.error("Could not delete data dir %s: %s", files_dir, e)

    # Blob copies (no-op outside Azure)
    keep_blobs = frozenset(f"data/{name}/{rel}" for rel in kept)
    for prefix in (f"{name}/", f"data/{name}/"):
        try:
            removed["blobs"] += azure_blob.delete_prefix(prefix, keep=keep_blobs) or 0
        except Exception as e:
            logging.warning("Blob cleanup failed for %s: %s", prefix, e)

    # Pinned analysetyper
    try:
        with _index_qt_lock:
            qt_map = _load_index_query_types()
            if qt_map.pop(name, None) is not None:
                _save_index_query_types(qt_map)
    except Exception as e:
        logging.warning("Could not drop query types for %s: %s", name, e)

    # Display name — a new bank created under the same key starts without it.
    try:
        with _bank_labels_lock:
            labels = _load_bank_labels()
            if labels.pop(name, None) is not None:
                _save_bank_labels(labels)
    except Exception as e:
        logging.warning("Could not drop label for %s: %s", name, e)

    # Skills switched on for it — same reason.
    try:
        with _skills_lock:
            skills = _load_skills()
            touched = False
            for s in skills.values():
                if name in (s.get("banks") or []):
                    s["banks"] = [b for b in s["banks"] if b != name]
                    touched = True
            if touched:
                _save_skills(skills)
    except Exception as e:
        logging.warning("Could not drop skills for %s: %s", name, e)

    return removed


@app.delete("/admin/indexes")
async def admin_delete_index():
    """Remove a whole dokumentbank: its entries, its built index and its files.

    Irreversible and large in blast radius, so the name has to be given twice —
    `index_name` and a matching `confirm` — which makes an accidental or
    mistargeted call fail instead of wiping the wrong bank.
    """
    name    = request.args.get("index_name", "")
    confirm = request.args.get("confirm", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if confirm != name:
        return jsonify({"error": "Pass confirm=<index_name> matching index_name"}), 400
    running = _active_builds.get(name)
    if running:
        # The job would put the index (and its blobs) back after the delete.
        return _build_running(name, f"«{name}» er opptatt med en annen jobb. "
                                    "Vent til den er ferdig før du sletter.")
    # Hold the bank's build slot while deleting, so no build can start on it.
    _active_builds[name] = _DELETING
    try:
        return await _delete_index(name)
    finally:
        if _active_builds.get(name) == _DELETING:
            _active_builds.pop(name, None)


_DELETING = "sletting"  # _active_builds marker while a bank is being deleted


def _build_running(name: str, message: str):
    """409 for a bank whose build slot is taken. `job_kind` says what holds
    it: "build" (reindex), "materialize" or "delete" (job_id null)."""
    holder = _active_builds.get(name)
    if holder == _DELETING:
        kind, job_id = "delete", None
    else:
        job_id = holder
        mode = (_reindex_jobs.get(holder) or {}).get("mode")
        kind = "materialize" if mode == "materialize" else "build"
    return jsonify({"error": message, "code": "build_running",
                    "job_id": job_id, "job_kind": kind}), 409


async def _delete_index(name: str):
    def _drop(data):
        if name not in data:
            return None, False
        entry_count = len(data.get(name) or [])
        data.pop(name, None)
        # Files the remaining banks still point at (seeded copies keep the
        # source bank's filnavn) must survive the delete (audit H5).
        return (entry_count, _referenced_real_paths(data)), True
    dropped = await _update_doc_store(_drop)
    if dropped is None:
        return jsonify({"error": f"Index '{name}' not found"}), 404
    entry_count, still_used = dropped
    # rmtree on the share, blob deletes and the settings stores: all blocking.
    removed = await asyncio.to_thread(_delete_bank_files_and_settings, name, entry_count, still_used)

    # Drop it from the loaded set so /query and /health stop advertising it.
    _indexes.pop(name, None)
    try:
        if name in _readiness["expected"]:
            _readiness["expected"].remove(name)
        _readiness["failed"].pop(name, None)
        _set_ready_state()   # recomputes "loaded" from _indexes
    except Exception as e:
        logging.warning("Readiness update failed after deleting %s: %s", name, e)

    return jsonify({"ok": True, "name": name, "removed": removed})


@app.get("/admin/query-types")
async def admin_list_query_types():
    """Every analysetype with its effective text, and whether it can be deleted.

    Labels for the built-ins live in the client, so they are reported as-is and
    only custom types carry one here."""
    eff = _effective_query_types()
    overrides = _load_prompt_overrides()
    out = []
    for qt, cfg in eff.items():
        # «Innebygd» covers both the compiled templates and the ones moved here,
        # since they behave the same: offered as standard, and read-only.
        builtin = qt in QUERY_TYPES or bool(cfg.get("builtin"))
        out.append({
            "key":              qt,
            "custom":           bool(cfg.get("custom")),
            "builtin":          builtin,
            "editable":         not builtin,
            # A built-in edited before they were locked can still be put back to
            # the text the code ships with.
            "has_override":     bool(overrides.get(qt)),
            "label":            cfg.get("label") or "",
            "description":      cfg.get("description") or "",
            "default_question": cfg.get("default_question") or "",
            "extract_system":   cfg.get("extract_system") or "",
            "aggregate_system": cfg.get("aggregate_system") or "",
            # A wizard-built type is reopened in the wizard, not in the text
            # boxes — the panel needs to know which it is before you click.
            "structured":       bool(cfg.get("structured")),
            "wizard":           cfg.get("wizard") or None,
        })
    # Standard templates first, then the ones still being worked on.
    out.sort(key=lambda r: (r["editable"], r["key"]))
    return jsonify({"query_types": out})


@app.post("/admin/query-types/suggest")
async def admin_suggest_query_type():
    """Draft both instructions from a name and a description, so a template can
    be started from what it should find rather than from a blank box."""
    body = await request.get_json(force=True) or {}
    label = (body.get("label") or "").strip()
    description = (body.get("description") or "").strip()
    if not description:
        return jsonify({"error": "Skriv en beskrivelse først — den er grunnlaget for forslaget."}), 400

    loop = asyncio.get_event_loop()
    try:
        out = await loop.run_in_executor(None, _suggest_query_type, label, description)
    except Exception as e:
        logging.warning("Prompt suggestion failed for %r: %s", label, e, exc_info=True)
        return jsonify({"error": "Kunne ikke foreslå instruksjoner."}), 502
    return jsonify({"ok": True, **out})


@app.post("/admin/query-types/compose")
async def admin_compose_query_type():
    """Write the four prompts from the wizard's answers, without saving anything.

    The wizard shows the result before you commit to it: the text here is the
    text a save would store, so what you approve is what runs."""
    body = await request.get_json(force=True) or {}
    try:
        spec = _clean_wizard_spec(body.get("wizard") or body)
        prompts = _compose_wizard_prompts(spec)
        _check_aggregate_prompt(prompts["aggregate_system"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, **prompts})


@app.post("/admin/query-types")
async def admin_create_query_type():
    """Create an analysetype. `wizard` builds a structured one from the veiviser's
    answers; `copy_from` seeds the prompts from an existing type, so a new one can
    start from something that already works."""
    body = await request.get_json(force=True) or {}
    try:
        key = _safe_qt_key((body.get("key") or "").strip().lower())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    with _custom_qt_lock:
        custom = _load_custom_query_types()
        if key in custom:
            return jsonify({"error": f"Analysetypen «{key}» finnes allerede."}), 409

        cfg = {}
        source = (body.get("copy_from") or "").strip()
        if source:
            base = _effective_query_types().get(source)
            if not base:
                return jsonify({"error": f"Ukjent analysetype å kopiere fra: {source}"}), 400
            for f in CUSTOM_QT_TEXT_FIELDS:
                cfg[f] = base.get(f) or ""
            # Copying a structured type copies its shape too, or the new one
            # would ask for JSON that nothing knows how to read back.
            for f in CUSTOM_QT_SPEC_FIELDS:
                if base.get(f) not in (None, ""):
                    cfg[f] = base[f]

        for f in CUSTOM_QT_TEXT_FIELDS:
            v = body.get(f)
            if isinstance(v, str) and v.strip():
                cfg[f] = v

        # The wizard writes the prompts and the shape together, and it goes last:
        # its answers are the source, so the text composed from them wins over a
        # copied prompt or a stale preview sent back with the form.
        if body.get("wizard"):
            try:
                cfg.update(_wizard_config(_clean_wizard_spec(body["wizard"])))
            except ValueError as e:
                return jsonify({"error": str(e)}), 400

        missing = [f for f in CUSTOM_QT_REQUIRED if not (cfg.get(f) or "").strip()]
        if missing:
            return jsonify({"error": f"Mangler: {', '.join(missing)}"}), 400
        try:
            _check_aggregate_prompt(cfg.get("aggregate_system"))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        # The data templates are plumbing, not instruction — fall back to the
        # free analysis ones so a new type never ships without placeholders.
        for f in ("extract_prompt", "aggregate_prompt"):
            if not (cfg.get(f) or "").strip():
                cfg[f] = QUERY_TYPES["free"][f]

        custom[key] = cfg
        _save_custom_query_types(custom)

    return jsonify({"ok": True, "key": key, "query_type": cfg})


@app.put("/admin/query-types/<qt>")
async def admin_update_query_type(qt):
    """Save an edited analysemal. Only a template made here can be written — a
    built-in is part of the product, and is read-only."""
    locked = _query_type_locked(qt)
    if locked:
        return jsonify({"error": locked}), 403

    body = await request.get_json(force=True) or {}

    with _custom_qt_lock:
        custom = _load_custom_query_types()
        if qt not in custom:
            return jsonify({"error": f"Unknown query_type: {qt}"}), 404
        cfg = dict(custom[qt])
        for f in CUSTOM_QT_TEXT_FIELDS:
            v = body.get(f)
            if isinstance(v, str):
                cfg[f] = v
        # Reopened in the wizard: the answers are the source, so both the
        # prompts and the JSON shape are rewritten from them.
        if body.get("wizard"):
            try:
                cfg.update(_wizard_config(_clean_wizard_spec(body["wizard"])))
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
        missing = [f for f in CUSTOM_QT_REQUIRED if not (cfg.get(f) or "").strip()]
        if missing:
            return jsonify({"error": f"Mangler: {', '.join(missing)}"}), 400
        try:
            _check_aggregate_prompt(cfg.get("aggregate_system"))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        custom[qt] = cfg
        _save_custom_query_types(custom)
    return jsonify({"ok": True, "query_type": qt, "effective": _effective_cfg(qt)})


@app.post("/admin/query-types/<qt>/builtin")
async def admin_set_query_type_builtin(qt):
    """Move a template into the standard set, or back out of it.

    An innebygd template is offered like the compiled ones and is read-only, so
    what a team relies on stops moving. The move back is the only way to edit it
    again — nothing here is one-way.
    """
    body = await request.get_json(force=True) or {}
    want = bool(body.get("builtin", True))

    if qt in QUERY_TYPES:
        return jsonify({"error": f"«{qt}» er allerede en innebygd analysemal."}), 400

    with _custom_qt_lock:
        custom = _load_custom_query_types()
        if qt not in custom:
            return jsonify({"error": f"Ukjent analysemal: {qt}"}), 404
        cfg = dict(custom[qt])
        if want:
            cfg["builtin"] = True
        else:
            cfg.pop("builtin", None)
        custom[qt] = cfg
        _save_custom_query_types(custom)

    return jsonify({"ok": True, "query_type": qt, "builtin": want})


@app.delete("/admin/query-types/<qt>")
async def admin_reset_query_type(qt):
    """Delete a template made here, or clear an older edit of a built-in.

    A built-in has the shipped text to fall back to, so this restores it. One
    moved to «innebygd» has no such default and is locked: move it back first."""
    if qt not in QUERY_TYPES:
        locked = _query_type_locked(qt)
        if locked:
            return jsonify({"error": locked}), 403
        # Custom types have no default to fall back to — deleting means removing.
        with _custom_qt_lock:
            custom = _load_custom_query_types()
            if qt not in custom:
                return jsonify({"error": f"Unknown query_type: {qt}"}), 404
            custom.pop(qt, None)
            _save_custom_query_types(custom)
        # Drop it from any index that pinned it, or those indexes would offer a
        # type that no longer exists.
        with _index_qt_lock:
            qt_map = _load_index_query_types()
            changed = False
            for name, keys in list(qt_map.items()):
                if qt in (keys or []):
                    qt_map[name] = [k for k in keys if k != qt]
                    changed = True
            if changed:
                _save_index_query_types(qt_map)
        return jsonify({"ok": True, "query_type": qt, "deleted": True})
    with _prompts_lock:
        data = _load_prompt_overrides()
        existed = data.pop(qt, None) is not None
        _save_prompt_overrides(data)
    return jsonify({"ok": True, "query_type": qt, "reset": existed, "effective": _effective_cfg(qt)})


def _pages_per_entry(idx, entries: list[dict]) -> dict:
    """The highest page number each entry's nodes mention, by admin key.

    One pass over the nodes, which are already in memory — the same walk the
    metadata refresh makes, and cheap enough to do on request.
    """
    by_key = {}
    for entry in entries:
        admin_key = _entry_admin_key(entry)
        if not admin_key:
            continue
        for k in _entry_node_keys(entry):
            by_key[k] = admin_key

    out: dict[str, int] = {}
    if not by_key:
        return out
    for node in idx.storage_context.docstore.docs.values():
        meta = node.metadata or {}
        admin_key = next((by_key[k] for k in _node_keys(meta) if k in by_key), None)
        if admin_key is None:
            continue
        try:
            page = int(str(meta.get("page_label") or meta.get("page") or "").strip())
        except (TypeError, ValueError):
            continue
        if page > out.get(admin_key, 0):
            out[admin_key] = page
    return out


@app.get("/admin/entries/stats")
async def admin_entry_stats():
    """Pages per document in one dokumentbank, for the admin list's summary.

    Keyed the way the list keys its rows, so a filtered list can add up only
    what it shows."""
    name = request.args.get("index_name", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    data = await _read_doc_store()
    entries = list(data.get(name, []))

    pages: dict = {}
    holder = _indexes.get(name)
    if holder and entries:
        loop = asyncio.get_event_loop()
        pages = await loop.run_in_executor(None, _pages_per_entry, holder["index"], entries)

    return jsonify({
        "index_name": name,
        "documents": len(entries),
        "pages": pages,
        # False when the bank isn't loaded here: no counts, rather than zeroes.
        "index_loaded": bool(holder),
    })


@app.get("/admin/entries")
async def admin_list_entries():
    name = request.args.get("index_name", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    data = await _read_doc_store()
    entries = list(data.get(name, []))
    return jsonify({"index_name": name, "entries": entries})


@app.post("/admin/reindex/backfill-manifest")
async def admin_backfill_manifest():
    """Record documents the index already contains as ingested.

    Only ever adds: an entry is marked ingested when the built index actually
    holds nodes for it. Anything genuinely missing stays unbuilt, so this can't
    hide real work by claiming something is done that isn't.
    """
    name = request.args.get("index_name", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    persist_dir = os.path.join(INDEX_STORAGE, name)
    if not os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        return jsonify({"error": f"«{name}» har ingen bygget indeks å lese fra."}), 404

    data = await _read_doc_store()
    entries = list(data.get(name) or [])
    if not entries:
        return jsonify({"error": f"«{name}» har ingen oppføringer."}), 404

    def _work():
        from utils.create_lab_vectorindex.ingest_pdfs import (
            _entry_key, _resolve_source_path,
            _load_processed_doc_ids, _update_processed_doc_ids, manifest_lock,
        )
        ctx = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(ctx)
        in_index = set(index.docstore.get_all_ref_doc_info() or {})

        matched, missing = [], []
        for e in entries:
            key = _entry_key(e)
            # The manifest key and the id the nodes were tagged with agree on
            # one platform but not always across them, so try both forms.
            candidates = {key}
            if e.get("url"):
                candidates.add(e["url"])
            elif e.get("filnavn"):
                try:
                    candidates.add(str(_resolve_source_path(
                        e["filnavn"], data_dir=DATA_DIR, index_name=name)))
                except Exception:
                    pass
                candidates.add(e["filnavn"])
            if candidates & in_index:
                matched.append(key)
            else:
                missing.append(key)

        with manifest_lock(INDEX_STORAGE, name):
            before = len(_load_processed_doc_ids(INDEX_STORAGE, name))
            after = len(_update_processed_doc_ids(INDEX_STORAGE, name, add=matched))
        return {
            "in_index": len(in_index),
            "entries": len(entries),
            "recorded": len(matched),
            "added": after - before,
            "still_unbuilt": missing,
        }

    loop = asyncio.get_event_loop()
    try:
        out = await loop.run_in_executor(None, _work)
    except Exception as e:
        logging.error("Manifest backfill failed for %s: %s", name, e, exc_info=True)
        return jsonify({"error": "Kunne ikke lese indeksen."}), 500

    return jsonify({"ok": True, "index_name": name, **out})


@app.get("/admin/reindex/pending")
async def admin_reindex_pending():
    """What an incremental build would change, from the ingest manifest.

    Answers with the entries that have never been read (or were marked for a
    re-read after an edit) and how many manifest keys no longer match anything
    in the list. Keys are returned in the same form the admin list uses, so the
    caller can flag the exact rows.
    """
    name = request.args.get("index_name", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    data = await _read_doc_store()
    entries = list(data.get(name, []))

    try:
        from utils.create_lab_vectorindex.ingest_pdfs import _entry_key, _load_processed_doc_ids
        processed = _load_processed_doc_ids(INDEX_STORAGE, name)
    except Exception as e:
        logging.warning("Could not read ingest manifest for %s: %s", name, e)
        # Unknown manifest → treat everything as unbuilt rather than claim it's done.
        return jsonify({
            "ok": True, "total": len(entries),
            "to_ingest": [_entry_admin_key(e) for e in entries], "to_prune": 0,
        })

    live_keys = {_entry_key(e) for e in entries}
    to_ingest = [_entry_admin_key(e) for e in entries if _entry_key(e) not in processed]
    return jsonify({
        "ok": True,
        "total": len(entries),
        "to_ingest": to_ingest,
        "to_prune": len(processed - live_keys),
    })


@app.post("/admin/entries")
async def admin_add_entry():
    name = request.args.get("index_name", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    content_type = (request.content_type or "").lower()
    replace_key = ""  # set for multipart uploads that replace an existing entry
    overwrite = False  # set to replace an entry whose key already exists

    def _truthy(v):
        return str(v or "").strip().lower() in ("1", "true", "yes", "on")

    if content_type.startswith("multipart/"):
        files = await request.files
        form = await request.form
        replace_key = (form.get("replace_key") or "").strip()
        overwrite = _truthy(form.get("overwrite"))
        uploaded = files.get("file")
        if not uploaded:
            return jsonify({"error": "Missing 'file' in multipart body"}), 400
        try:
            fname = _safe_filename(uploaded.filename or "")
            _check_upload_ext(fname)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        dest_dir = _files_dir_for(name)
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, fname)
        # Saved under a temporary name first: whether it may replace a file
        # already at dest_path is decided below, under the store lock (H6).
        # Short and fixed-length, so any accepted fname still fits; the .tmp
        # suffix keeps blob folder uploads from picking it up.
        upload_tmp = os.path.join(dest_dir, f".upload-{uuid.uuid4().hex}.tmp")
        try:
            await uploaded.save(upload_tmp)
        except OSError as e:
            logging.error("Could not save upload %r for %s: %s", fname, name, e, exc_info=True)
            _remove_quietly(upload_tmp)
            return jsonify({"error": "Filen ble ikke lagret."}), 500
        if not os.path.isfile(upload_tmp) or os.path.getsize(upload_tmp) == 0:
            _remove_quietly(upload_tmp)
            return jsonify({"error": "Filen ble ikke lagret, eller den er tom."}), 500

        entry = {
            "tittel":           form.get("tittel") or "",
            "filnavn":          dest_path,
            "publisert_arstall":(int(form.get("publisert_arstall")) if (form.get("publisert_arstall") or "").strip().isdigit() else None),
            "publisert_av":     form.get("publisert_av") or "",
            "type_kilde":       form.get("type_kilde") or "",
            "malgruppe":        form.get("malgruppe") or "",
            "antall_deltakere": form.get("antall_deltakere") or None,
            "segment":          form.get("segment") or "",
            "dokumentkategori": form.get("dokumentkategori") or "",
            "oppsummering":     form.get("oppsummering") or "",
            "kilde_url":        form.get("kilde_url") or "",
            "kilde_type":       form.get("kilde_type") or "",
        }
    else:
        upload_tmp = dest_path = None
        body = await request.get_json(force=True) or {}
        overwrite = _truthy(body.pop("overwrite", False))
        if not body.get("url") and not body.get("filnavn"):
            return jsonify({"error": "Entry must include 'url' or 'filnavn'"}), 400
        try:
            _validate_json_filnavn(body.get("filnavn") or "")
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        entry = body

    try:
        def _work():
            with _doc_store_lock:
                return _add_entry_locked(name, entry, replace_key, overwrite, upload_tmp, dest_path)
        payload, status = await asyncio.to_thread(_work)
        return jsonify(payload), status
    finally:
        if upload_tmp:
            _remove_quietly(upload_tmp)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _same_file_entry(entries: list, real_path: str, bank: str):
    """Index of the entry whose stored file is `real_path`, if any. Catches an
    upload that would land on a file an entry with a differently spelled key
    (relative vs absolute filnavn) already uses."""
    from utils.create_lab_vectorindex.ingest_pdfs import _resolve_source_path
    for i, e in enumerate(entries):
        if e.get("filnavn"):
            p = _resolve_source_path(e["filnavn"], data_dir=DATA_DIR, index_name=bank)
            if os.path.realpath(str(p)) == real_path:
                return i
    return None


def _add_entry_locked(name, entry, replace_key, overwrite, upload_tmp, dest_path):
    """The store half of POST /admin/entries; caller holds _doc_store_lock.
    Returns (payload, status): it runs in a worker thread.
    An upload waits at `upload_tmp` and is moved onto `dest_path` only once the
    entry is accepted, so a rejected upload never touches the existing file."""

    def _commit_upload():
        if upload_tmp:
            os.replace(upload_tmp, dest_path)
            # Mirror to blob (no-op outside Azure)
            azure_blob.upload_data_file(dest_path, name, os.path.basename(dest_path))

    data = _load_full_doc_store()
    entries = list(data.get(name, []))
    new_key = _entry_admin_key(entry)

    def _conflict(skip_idx=None):
        """Index of another entry with the same key or, for an upload, the same file."""
        for i, e in enumerate(entries):
            if i != skip_idx and new_key and _entry_admin_key(e) == new_key:
                return i
        if upload_tmp and os.path.exists(dest_path):
            i = _same_file_entry(entries, os.path.realpath(dest_path), name)
            if i is not None and i != skip_idx:
                return i
        return None

    def _duplicate(idx):
        key = _entry_admin_key(entries[idx])
        return {
            "error": f"Entry with key '{key}' already exists",
            "code": "duplicate",
            "conflict_key": key,
        }, 409

    # Replace an existing entry in place — e.g. swap a URL entry that the
    # server can't fetch (regjeringen.no 403s the Azure IP) for an uploaded
    # copy of the same document. Carry over metadata the form left blank and
    # default kilde_url to the replaced URL so citations still link out.
    if replace_key:
        old_idx = next((i for i, e in enumerate(entries)
                        if _entry_admin_key(e) == replace_key), None)
        if old_idx is None:
            return {"error": f"Entry to replace not found: '{replace_key}'"}, 404
        clash = _conflict(skip_idx=old_idx)
        if clash is not None:
            return _duplicate(clash)
        old = entries[old_idx]
        for k, v in old.items():
            if k not in ("url", "filnavn") and not entry.get(k):
                entry[k] = v
        old_url = old.get("url") or ""
        if old_url and not entry.get("kilde_url"):
            entry["kilde_url"] = old_url
            if not entry.get("kilde_type") and old_url.lower().split("?")[0].endswith(".pdf"):
                entry["kilde_type"] = "pdf"
        _commit_upload()
        entries[old_idx] = entry
        data[name] = entries
        _save_full_doc_store(data)
        # The replaced source is gone from the list — the next build prunes
        # its nodes and reads the replacement.
        purge = _forget_ingested_key(name, old)
        return {"ok": True, "entry": entry, "replaced_key": replace_key, "purged": purge}, 200

    dup_idx = _conflict()
    if dup_idx is not None:
        if not overwrite:
            return _duplicate(dup_idx)
        # Overwrite: replace the existing entry in place, carrying over any
        # metadata the new submission left blank so a quick re-upload doesn't
        # wipe previously-entered fields.
        old = entries[dup_idx]
        for k, v in old.items():
            if k not in ("url", "filnavn") and not entry.get(k):
                entry[k] = v
        _commit_upload()
        entries[dup_idx] = entry
        data[name] = entries
        _save_full_doc_store(data)
        # The file on disk was just replaced. Clearing the manifest key makes
        # the next build read the new document instead of skipping it as
        # already ingested; the build replaces its nodes.
        purge = _forget_ingested_key(name, old)
        return {"ok": True, "entry": entry, "replaced_key": _entry_admin_key(old), "purged": purge}, 200

    _commit_upload()
    entries.append(entry)
    data[name] = entries
    _save_full_doc_store(data)
    return {"ok": True, "entry": entry}, 200


@app.put("/admin/entries")
async def admin_update_entry():
    name = request.args.get("index_name", "")
    key  = request.args.get("key", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not key:
        return jsonify({"error": "Missing 'key' query param"}), 400

    body = await request.get_json(force=True) or {}

    def _update(data):
        entries = list(data.get(name, []))
        for i, e in enumerate(entries):
            if _entry_admin_key(e) == key:
                merged = {**e, **body}
                # Don't allow changing the key fields via PUT — use delete + add
                # for that. A field the entry didn't have stays absent (no
                # "url": null on a file entry).
                for k in ("url", "filnavn"):
                    if k in e:
                        merged[k] = e[k]
                    else:
                        merged.pop(k, None)
                entries[i] = merged
                data[name] = entries
                return merged, True
        return None, False
    updated = await _update_doc_store(_update)
    if updated is None:
        return jsonify({"error": "Entry not found"}), 404

    # The edit changed labels, not text: the loaded index only needs its copy of
    # them rewritten, which takes effect at once. No re-reading, no embeddings,
    # and the document stays built. An index not loaded here picks the labels up
    # when it loads.
    nodes = 0
    holder = _indexes.get(name)
    if holder:
        loop = asyncio.get_event_loop()
        nodes = await loop.run_in_executor(
            None, _refresh_index_metadata, name, holder["index"], [updated])
    return jsonify({"ok": True, "entry": updated, "nodes_updated": nodes})


@app.delete("/admin/entries")
async def admin_delete_entry():
    name = request.args.get("index_name", "")
    key  = request.args.get("key", "")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not key:
        return jsonify({"error": "Missing 'key' query param"}), 400

    def _delete(data):
        entries = list(data.get(name, []))
        remaining = [e for e in entries if _entry_admin_key(e) != key]
        if len(remaining) == len(entries):
            return False, False
        data[name] = remaining
        return True, True
    if not await _update_doc_store(_delete):
        return jsonify({"error": "Entry not found"}), 404

    # Nothing to do to the index here: the next build notices the entry is gone
    # from the list and prunes its nodes. That keeps the delete undoable.
    return jsonify({"ok": True, "removed_key": key})


def _run_materialize_job(job_id: str, name: str, loop: asyncio.AbstractEventLoop):
    """Download every URL entry of `name` into data/<name>/ as a real PDF and
    rewrite it to a file entry, so the index no longer depends on the live URL.
    Streams events into _reindex_jobs[job_id] (same shape as a reindex job)."""
    job = _reindex_jobs[job_id]
    failed = False

    def _emit(ev):
        nonlocal failed
        ev = dict(ev)
        ev["ts"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if ev.get("event") == "error":
            failed = True
        loop.call_soon_threadsafe(job["events"].append, ev)

    def _finish():
        # Final status and the bank's build slot change together (see
        # _run_reindex_job), so a client can start the build right after.
        job["status"] = "error" if failed else "done"
        if _active_builds.get(name) == job_id:
            _active_builds.pop(name, None)

    try:
        from utils.create_lab_vectorindex.materialize_sources import materialize_index
        # materialize_index emits its own terminal "done" event via on_progress.
        materialize_index(
            document_store_path=DOCUMENT_STORE_PATH,
            index_name=name,
            data_dir=DATA_DIR,
            dry_run=False,
            push_blob=True,
            on_progress=_emit,
        )
    except (Exception, SystemExit) as e:  # materialize_index exits on an unknown bank
        logging.error("Materialize job %s failed: %s", job_id, e, exc_info=True)
        _emit({"event": "error", "message": "Kunne ikke hente kildene. Detaljer står i serverloggen."})
    finally:
        loop.call_soon_threadsafe(_finish)


def _run_reindex_job(job_id: str, name: str, loop: asyncio.AbstractEventLoop, mode: str = "incremental"):
    """Run ingest_pdfs.run_incremental_ingest and stream events into _reindex_jobs[job_id].

    mode:
      "incremental" — only ingest new entries (default)
      "full"        — delete existing index + manifest first, then ingest everything
    """
    job = _reindex_jobs[job_id]
    failed = False

    def _emit(ev):
        nonlocal failed
        ev = dict(ev)
        ev["ts"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if ev.get("event") == "error":
            failed = True
        loop.call_soon_threadsafe(job["events"].append, ev)

    def _finish():
        # The status changes only here, after the reload and the blob upload:
        # ingest's own "done" event comes before the new index is in memory.
        # The bank's build slot is released in the same step, so a client that
        # sees the final status can start the next build straight away.
        job["status"] = "error" if failed else "done"
        if _active_builds.get(name) == job_id:
            _active_builds.pop(name, None)

    try:
        _build_bank(name, mode, _emit)
    except Exception as e:
        logging.error("Reindex job %s failed: %s", job_id, e, exc_info=True)
        from utils.create_lab_vectorindex.ingest_pdfs import public_error_message
        _emit({"event": "error", "message": public_error_message(e)})
    finally:
        loop.call_soon_threadsafe(_finish)


def _build_bank(name: str, mode: str, _emit) -> None:
    """The body of a reindex job: clear (full), sync, ingest, reload, upload."""
    # Lazy import to avoid heavy startup cost
    from utils.create_lab_vectorindex.ingest_pdfs import run_incremental_ingest

    if mode == "full":
        import shutil
        persist_dir = os.path.join(INDEX_STORAGE, name)
        if os.path.isdir(persist_dir):
            shutil.rmtree(persist_dir)
            _emit({"event": "cleared", "message": f"Deleted local index for '{name}'"})
        # Also clear blob copy so old chunks don't linger (no-op outside Azure)
        try:
            removed = azure_blob.delete_prefix(f"{name}/")
            if removed:
                _emit({"event": "cleared", "message": f"Deleted {removed} blobs under {name}/"})
        except Exception as e:
            logging.warning("Blob cleanup failed for %s: %s", name, e)
            _emit({"event": "cleared_failed", "message": "Kunne ikke slette blob-kopien av indeksen."})

    # Pull the latest document_store.json + data files from blob so freshly
    # materialized entries and their PDFs are available without an app
    # restart (no-op outside Azure).
    if azure_blob.ENABLED:
        try:
            with _doc_store_lock:
                azure_blob.download_file("document_store.json", DOCUMENT_STORE_PATH)
            pulled = azure_blob.download_prefix(f"data/{name}/", os.path.join(DATA_DIR, name))
            if pulled:
                _emit({"event": "synced", "message": f"Pulled {pulled} data file(s) from blob"})
        except Exception as e:
            logging.warning("Blob pre-sync failed for %s: %s", name, e)
            _emit({"event": "sync_failed", "message": "Kunne ikke hente filer fra blob."})

    run_incremental_ingest(
        storage=INDEX_STORAGE,
        name=name,
        document_store_path=DOCUMENT_STORE_PATH,
        on_progress=_emit,
        data_dir=DATA_DIR,
    )

    # If nothing was ingested, no index exists on disk — report clearly
    # instead of crashing the reload with a FileNotFoundError.
    persist_dir = os.path.join(INDEX_STORAGE, name)
    if not os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        _emit({"event": "error", "message": (
            f"Ingen dokumenter ble indeksert for '{name}' — alle kilder feilet "
            f"eller var tomme (se advarsler over). Indeksen ble ikke opprettet."
        )})
        return

    # The bank may have been removed from the list meanwhile (the API refuses
    # a delete during a build, but the store can change by other means). Then
    # don't put its index back in memory or in blob.
    with _doc_store_lock:
        still_listed = name in _load_full_doc_store()
    if not still_listed:
        _emit({"event": "error", "message": f"Dokumentbanken «{name}» ble slettet under byggingen."})
        return

    # Reload the in-memory index so /query sees new content immediately
    try:
        ctx = StorageContext.from_defaults(persist_dir=persist_dir)
        idx = load_index_from_storage(ctx)
        local_store = os.path.join(persist_dir, "document_store.json")
        doc_store_path = local_store if os.path.isfile(local_store) else DOCUMENT_STORE_PATH
        _refresh_loaded_index(name, idx, doc_store_path)
        _indexes[name] = {"index": idx, "doc_store_path": doc_store_path}
        # Refresh readiness so a reindex can recover a previously-failed index.
        if name not in _readiness["expected"]:
            _readiness["expected"].append(name)
        _readiness["failed"].pop(name, None)
        _set_ready_state()
        _emit({"event": "reload", "message": f"In-memory index '{name}' reloaded"})
    except Exception as e:
        logging.error("Failed to reload index %s after reindex: %s", name, e, exc_info=True)
        _emit({"event": "reload_failed", "message": "Kunne ikke laste den nye indeksen inn i minnet."})

    # Mirror the updated index files back to blob (no-op outside Azure)
    try:
        uploaded = azure_blob.upload_index_dir(INDEX_STORAGE, name)
        if uploaded:
            _emit({"event": "blob_upload", "message": f"Uploaded {uploaded} index files to blob"})
    except Exception as e:
        logging.error("Blob upload failed for index %s: %s", name, e, exc_info=True)
        _emit({"event": "blob_upload_failed", "message": "Kunne ikke laste opp indeksen til blob."})


@app.post("/admin/reindex")
async def admin_reindex():
    name = request.args.get("index_name", "")
    mode = request.args.get("mode", "incremental")
    try:
        _safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if mode not in ("incremental", "full"):
        return jsonify({"error": f"Invalid mode: {mode!r} (expected 'incremental' or 'full')"}), 400

    running = _active_builds.get(name)
    if running:
        return _build_running(name, f"«{name}» er opptatt med en annen jobb. Vent til den er ferdig.")
    if len(_active_builds) >= MAX_CONCURRENT_BUILDS:
        return _too_busy("byggejobber")

    job_id = str(uuid.uuid4())
    _reindex_jobs[job_id] = {"status": "running", "events": [], "index_name": name, "mode": mode}
    _active_builds[name] = job_id

    loop = asyncio.get_event_loop()
    loop.run_in_executor(_build_executor, _run_reindex_job, job_id, name, loop, mode)
    return jsonify({"job_id": job_id, "mode": mode})


@app.get("/admin/reindex/<job_id>")
async def admin_reindex_poll(job_id):
    job = _reindex_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    try:
        last = _last_param()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    new_events = job["events"][last:]
    return jsonify({
        "status": job["status"],
        "index_name": job.get("index_name"),
        "events": new_events,
        "total": len(job["events"]),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80)