"""Configuration from the environment, read once at import.

Every module reads these as `config.NAME` at call time (never `from config
import NAME`), so a test can point a path at a tmp dir by patching this module.
"""
import logging
import os
import re

from dotenv import find_dotenv, load_dotenv

# .env fills in what the environment doesn't set (it never overrides).
load_dotenv(find_dotenv())

# ── Environment detection ─────────────────────────────────────────────────────


def running_locally():
    if 'WEBSITE_SITE_NAME' in os.environ or 'FUNCTIONS_WORKER_RUNTIME' in os.environ:
        return False
    else:
        print("Logging info locally")
        return True

LOCAL = running_locally()

# ── Config ────────────────────────────────────────────────────────────────────


def path_setting(env_var: str, default: str) -> str:
    """A path from the environment, used exactly as given (absolute or
    relative). Only the built-in default is made relative to the working
    directory when running locally ("/data" → "./data"); prefixing "." to a
    configured value turned "/mnt/x" into "./mnt/x" and "C:\\x" into ".C:\\x"."""
    value = os.getenv(env_var)
    if value:
        return value
    return ("." + default) if LOCAL else default


INDEX_STORAGE     = path_setting("INDEX_STORAGE", "/blobstorage/chatbot")
DATA_DIR          = path_setting("DATA_DIR", "/data")
SIMILARITY_TOP_K  = int(os.getenv("SIMILARITY_TOP_K",   "5"))
SIMILARITY_CUTOFF = float(os.getenv("SIMILARITY_CUTOFF", "0.3"))

# ── Security limits ───────────────────────────────────────────────────────────
# Cap request bodies (uploads) and server-side URL fetches so a single request
# can't exhaust memory/disk. Tunable via env for unusually large documents.
MAX_UPLOAD_BYTES      = int(os.getenv("MAX_UPLOAD_BYTES",      str(100 * 1024 * 1024)))  # 100 MB
FETCH_URL_MAX_BYTES   = int(os.getenv("FETCH_URL_MAX_BYTES",   str(100 * 1024 * 1024)))  # 100 MB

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
if LOCAL:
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
LOCAL_SETTINGS_DIR = "./utils/create_lab_vectorindex"
SETTINGS_DIR = os.getenv("SETTINGS_DIR") or (
    LOCAL_SETTINGS_DIR if LOCAL or not _doc_store_env else os.path.dirname(_doc_store_env)
)


# Path settings that must be set in Azure (README, "Stier — må settes"):
# without them the app writes to the app folder or /tmp and loses state on the
# next restart or deploy.
REQUIRED_AZURE_PATH_VARS = ("DOCUMENT_STORE_PATH", "INDEX_STORAGE", "DATA_DIR")


def config_warnings(env=os.environ, local: bool = LOCAL) -> list[str]:
    """Problems with the path configuration, for the startup log and /health."""
    if local:
        return []
    warnings = [f"{var} er ikke satt: data lagres på et sted som ikke overlever omstart."
                for var in REQUIRED_AZURE_PATH_VARS if not env.get(var)]
    if not env.get("SETTINGS_DIR") and not env.get("DOCUMENT_STORE_PATH"):
        warnings.append("SETTINGS_DIR er ikke satt (og heller ikke DOCUMENT_STORE_PATH): "
                        "innstillingsfiler uten egen *_STORE_PATH lagres i app-mappa.")
    return warnings


CONFIG_WARNINGS = config_warnings()


def settings_path(env_var: str, filename: str) -> str:
    return os.getenv(env_var) or os.path.join(SETTINGS_DIR, filename)


# Editable per-query-type prompt overrides (persisted + mirrored to blob).
PROMPTS_STORE_PATH = settings_path("PROMPTS_STORE_PATH", "query_type_prompts.json")
PROMPTS_BLOB_NAME = "query_type_prompts.json"
CUSTOM_QT_STORE_PATH = settings_path("CUSTOM_QT_STORE_PATH", "custom_query_types.json")
CUSTOM_QT_BLOB_NAME = "custom_query_types.json"

# Per-index list of enabled analysetyper (query types). Maps {index_name: [keys]}.
# An index without an entry falls back to the client's built-in defaults.
INDEX_QT_STORE_PATH = settings_path("INDEX_QT_STORE_PATH", "index_query_types.json")
INDEX_QT_BLOB_NAME = "index_query_types.json"
EXAMPLES_STORE_PATH = settings_path("EXAMPLES_STORE_PATH", "example_questions.json")
EXAMPLES_BLOB_NAME = "example_questions.json"
# Display names for the banks, {index_name: label}. The key itself stays: it is
# the folder name on disk and in blob, and part of every stored file path.
BANK_LABELS_STORE_PATH = settings_path("BANK_LABELS_STORE_PATH", "bank_labels.json")
BANK_LABELS_BLOB_NAME = "bank_labels.json"
# Skills: a prompt that answers a question from one search across the whole
# bank, {key: {label, description, prompt, top_k, banks}}. The analysemaler
# read every document; a skill reads the passages most like the question.
SKILLS_STORE_PATH = settings_path("SKILLS_STORE_PATH", "skills.json")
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


# ── Jobs ──────────────────────────────────────────────────────────────────────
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

# ── Per-user conversation history ─────────────────────────────────────────────
# Stored as one JSON file per user on the (durable) index file share.
USER_HISTORY_DIR = os.path.join(INDEX_STORAGE, "_user_history")
HISTORY_MAX_SERVER = 50


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    # The Azure SDK logs every HTTP request at INFO. With Application Insights on,
    # the exporter's own requests and failures were logged, picked up as telemetry,
    # exported and logged again — one round a second. Keep the exporter's messages
    # on the console only, and drop the per-request lines.
    logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
    exporter_log = logging.getLogger("azure.monitor.opentelemetry.exporter")
    exporter_log.propagate = False
    if not exporter_log.handlers:  # one console handler, however many apps are made
        exporter_log.addHandler(logging.StreamHandler())


def log_config() -> None:
    """The startup banner: configuration errors first, then where things live."""
    import azure_blob

    for w in CONFIG_WARNINGS:
        logging.error("[config] KONFIGURASJONSFEIL: %s", w)
    print(f"[config] LOCAL={LOCAL}", flush=True)
    print(f"[config] INDEX_STORAGE={INDEX_STORAGE}", flush=True)
    print(f"[config] DATA_DIR={DATA_DIR}", flush=True)
    print(f"[config] DOCUMENT_STORE_PATH (fallback)={DOCUMENT_STORE_PATH}", flush=True)
    for blob_name, path in SETTINGS_BLOBS:
        print(f"[config] settings {blob_name} -> {path}", flush=True)
    print(f"[config] BLOB_SYNC: enabled={azure_blob.ENABLED}  in_azure={azure_blob.IN_AZURE}  "
          f"container={azure_blob.CONTAINER_NAME!r}", flush=True)
