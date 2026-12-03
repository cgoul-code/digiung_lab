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
import logging
import os
import re
import uuid

from server import config  # loads .env before anything reads the environment

from quart import Quart, request, jsonify
from quart_cors import cors

# Note: SimpleVectorStore does not support nested MetadataFilters, so the whole
# filter tree must stay a flat list of MetadataFilter (multi-value → IN).
from aggregate_workflow import QUERY_TYPES
from server import llm, state
from server.errors import too_busy
from server.storage.banks import (
    delete_bank_files_and_settings as _delete_bank_files_and_settings,
    referenced_real_paths as _referenced_real_paths,
)
from server.indexes import registry as index_registry
from server.jobs import build
from server.jobs.registry import DELETING, JobRegistry
from server.routes import public
from server.routes import admin_entries
from server.routes import files
from server.routes import aggregate
from server.routes import skills
from server.routes import query
from server.routes import history
from server.storage import settings
from server.storage.doc_store import (
    entry_admin_key as _entry_admin_key,
    read as _read_doc_store,
    update as _update_doc_store,
)
from server.analysis.query_types import (
    CUSTOM_QT_REQUIRED,
    CUSTOM_QT_SPEC_FIELDS,
    CUSTOM_QT_TEXT_FIELDS,
    clean_query_type_keys as _clean_query_type_keys,
    effective_cfg as _effective_cfg,
    effective_query_types as _effective_query_types,
    query_type_locked as _query_type_locked,
    safe_qt_key as _safe_qt_key,
    suggest_query_type as _suggest_query_type,
)
from server.analysis.wizard import (
    check_aggregate_prompt as _check_aggregate_prompt,
    clean_wizard_spec as _clean_wizard_spec,
    compose_wizard_prompts as _compose_wizard_prompts,
    wizard_config as _wizard_config,
)
from server.skills.service import (
    clean_skill as _clean_skill,
    parse_skill_markdown as _parse_skill_markdown,
    skill_key_from as _skill_key_from,
)
from server.validation import (
    last_param as _last_param,
    safe_index_name as _safe_index_name,
)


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


MAX_EXAMPLES = 8
MAX_EXAMPLE_LEN = 300


MAX_BANK_LABEL_LEN = 80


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
        if name in _jobs_registry().active_builds:
            return _jobs_registry().build_running(name, f"«{name}» er opptatt. Prøv igjen om litt.")
        if len(_jobs_registry().active_builds) >= config.MAX_CONCURRENT_BUILDS:
            return too_busy("byggejobber")
        materialize_job_id = str(uuid.uuid4())
        _jobs_registry().active_builds[name] = materialize_job_id
        _jobs_registry().builds[materialize_job_id] = {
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
            _jobs_registry().active_builds.pop(name, None)
            _jobs_registry().builds.pop(materialize_job_id, None)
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
        loop.run_in_executor(_jobs_registry().build_executor, build.run_materialize_job, materialize_job_id, name, loop)

    return jsonify({"ok": True, "name": name, "count": len(cleaned),
                    "query_types": qt_keys, "materialize_job_id": materialize_job_id})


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
    running = _jobs_registry().active_builds.get(name)
    if running:
        # The job would put the index (and its blobs) back after the delete.
        return _jobs_registry().build_running(name, f"«{name}» er opptatt med en annen jobb. "
                                    "Vent til den er ferdig før du sletter.")
    # Hold the bank's build slot while deleting, so no build can start on it.
    _jobs_registry().active_builds[name] = DELETING
    try:
        return await _delete_index(name)
    finally:
        if _jobs_registry().active_builds.get(name) == DELETING:
            _jobs_registry().active_builds.pop(name, None)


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
    _registry().drop(name)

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

    persist_dir = os.path.join(config.INDEX_STORAGE, name)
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
        index = index_registry.load_index(persist_dir)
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
                        e["filnavn"], data_dir=config.DATA_DIR, index_name=name)))
                except Exception:
                    pass
                candidates.add(e["filnavn"])
            if candidates & in_index:
                matched.append(key)
            else:
                missing.append(key)

        with manifest_lock(config.INDEX_STORAGE, name):
            before = len(_load_processed_doc_ids(config.INDEX_STORAGE, name))
            after = len(_update_processed_doc_ids(config.INDEX_STORAGE, name, add=matched))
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
        processed = _load_processed_doc_ids(config.INDEX_STORAGE, name)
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

    running = _jobs_registry().active_builds.get(name)
    if running:
        return _jobs_registry().build_running(name, f"«{name}» er opptatt med en annen jobb. Vent til den er ferdig.")
    if len(_jobs_registry().active_builds) >= config.MAX_CONCURRENT_BUILDS:
        return too_busy("byggejobber")

    job_id = str(uuid.uuid4())
    _jobs_registry().builds[job_id] = {"status": "running", "events": [], "index_name": name, "mode": mode}
    _jobs_registry().active_builds[name] = job_id

    loop = asyncio.get_event_loop()
    loop.run_in_executor(_jobs_registry().build_executor, build.run_reindex_job, job_id, name, loop, mode)
    return jsonify({"job_id": job_id, "mode": mode})


@app.get("/admin/reindex/<job_id>")
async def admin_reindex_poll(job_id):
    job = _jobs_registry().builds.get(job_id)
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