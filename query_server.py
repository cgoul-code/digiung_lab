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

from server import config  # loads .env before anything reads the environment

from quart import Quart
from quart_cors import cors

# Note: SimpleVectorStore does not support nested MetadataFilters, so the whole
# filter tree must stay a flat list of MetadataFilter (multi-value → IN).
from server import llm, state
from server.indexes import registry as index_registry
from server.jobs.registry import JobRegistry
from server.routes import public
from server.routes import reindex
from server.routes import admin_query_types
from server.routes import admin_skills
from server.routes import admin_banks
from server.routes import admin_entries
from server.routes import files
from server.routes import aggregate
from server.routes import skills
from server.routes import query
from server.routes import history
from server.storage import settings


# Settings stores, under their old names until the routes move out.
_prompts_lock = settings.prompt_overrides.lock
_load_prompt_overrides = settings.prompt_overrides.load
_save_prompt_overrides = settings.prompt_overrides.save
_custom_qt_lock = settings.custom_query_types.lock
_load_custom_query_types = settings.custom_query_types.load
_save_custom_query_types = settings.custom_query_types.save
_index_qt_lock = settings.index_query_types.lock
_load_index_query_types = settings.index_query_types.load
_save_index_query_types = settings.index_query_types.save
_examples_lock = settings.example_questions.lock
_load_example_questions = settings.example_questions.load
_save_example_questions = settings.example_questions.save
_bank_labels_lock = settings.bank_labels.lock
_load_bank_labels = settings.bank_labels.load
_save_bank_labels = settings.bank_labels.save
_skills_lock = settings.skills.lock
_load_skills = settings.skills.load
_save_skills = settings.skills.save

config.configure_logging()
config.log_config()

# ── Models and state ──────────────────────────────────────────────────────────
llm.configure_llama_index()
state.install(state.AppState())


def _registry() -> index_registry.IndexRegistry:
    return state.current().indexes


def _jobs_registry() -> JobRegistry:
    return state.current().jobs


# ── App setup ─────────────────────────────────────────────────────────────────

app = Quart(__name__)
# Content-Disposition is exposed so the client can read the file name of a
# report download (cross-origin responses hide it otherwise).
app = cors(app, allow_origin=config.CORS_ALLOWED_ORIGINS, expose_headers=["Content-Disposition"])
# Reject oversized request bodies before they're buffered (uploads, JSON).
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
app.register_blueprint(public.bp)
app.register_blueprint(reindex.bp)
app.register_blueprint(admin_query_types.bp)
app.register_blueprint(admin_skills.bp)
app.register_blueprint(admin_banks.bp)
app.register_blueprint(admin_entries.bp)
app.register_blueprint(files.bp)
app.register_blueprint(aggregate.bp)
app.register_blueprint(skills.bp)
app.register_blueprint(query.bp)
app.register_blueprint(history.bp)


@app.before_serving
async def _spawn_loader_after_bind():
    loop = asyncio.get_event_loop()
    loop.create_task(state.current().indexes.load_all_guarded())
    print("[server] Server is live. Indexes loading in background...", flush=True)


# ── Document store endpoint ──────────────────────────────────────────────────


# ── Routes ────────────────────────────────────────────────────────────────────


# ── Admin API ────────────────────────────────────────────────────────────────
# Manage document_store.json + uploaded files + trigger reindex jobs from the UI


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80)