"""Admin: creating and deleting banks, and their per-bank settings (example
questions, display name, analysetyper)."""
import asyncio
import uuid

from quart import Blueprint, jsonify, request

from server import config, state
from server.analysis.query_types import (
    clean_query_type_keys,
    effective_query_types,
)
from server.errors import too_busy
from server.jobs import build
from server.jobs.registry import DELETING
from server.storage import doc_store, settings
from server.storage.banks import delete_bank_files_and_settings, referenced_real_paths
from server.validation import safe_index_name

bp = Blueprint("admin_banks", __name__)

MAX_EXAMPLES = 8
MAX_EXAMPLE_LEN = 300
MAX_BANK_LABEL_LEN = 80


@bp.get("/admin/example-questions")
async def admin_example_questions():
    """Per-bank example questions as {index_name: [question, ...]}.
    Banks without an entry use the client's generic set."""
    with settings.example_questions.lock:
        return jsonify(settings.example_questions.load())


@bp.put("/admin/example-questions/<index_name>")
async def admin_set_example_questions(index_name):
    """Replace a bank's example questions.

    An empty list clears the entry, which puts the bank back on the generic
    set — that is how you undo a customisation, not an error."""
    try:
        safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    known = await doc_store.read()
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

    with settings.example_questions.lock:
        data = settings.example_questions.load()
        if questions:
            data[index_name] = questions
        else:
            data.pop(index_name, None)
        settings.example_questions.save(data)

    return jsonify({"ok": True, "index_name": index_name,
                    "questions": questions, "using_defaults": not questions})


@bp.put("/admin/bank-labels/<index_name>")
async def admin_set_bank_label(index_name):
    """Rename a bank as it is shown. An empty label goes back to the key."""
    try:
        safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    known = await doc_store.read()
    if index_name not in known:
        return jsonify({"error": f"Ukjent dokumentbank: {index_name}"}), 404

    body = await request.get_json(force=True) or {}
    label = body.get("label")
    if not isinstance(label, str):
        return jsonify({"error": "Forventet 'label' som tekst"}), 400
    label = " ".join(label.split())
    if len(label) > MAX_BANK_LABEL_LEN:
        return jsonify({"error": f"Navnet kan være høyst {MAX_BANK_LABEL_LEN} tegn."}), 400

    with settings.bank_labels.lock:
        data = settings.bank_labels.load()
        taken = {v.casefold() for k, v in data.items() if k != index_name}
        taken |= {k.casefold() for k in known if k != index_name}
        if label and label.casefold() in taken:
            return jsonify({"error": f"«{label}» er allerede navnet på en annen dokumentbank."}), 409
        if label and label != index_name:
            data[index_name] = label
        else:
            data.pop(index_name, None)
        settings.bank_labels.save(data)

    return jsonify({"ok": True, "index_name": index_name, "label": label or index_name})


@bp.get("/admin/index-query-types")
async def admin_index_query_types():
    """Return the per-index list of enabled analysetyper as {index_name: [keys]}.
    Indexes without an entry use the client's built-in per-type defaults."""
    with settings.index_query_types.lock:
        return jsonify(settings.index_query_types.load())


@bp.put("/admin/index-query-types/<index_name>")
async def admin_set_index_query_types(index_name):
    """Set which analysetyper a bank offers.

    An empty list clears the entry, which puts the bank back on each type's own
    default rule — that is a real state, not an error, so it is how you undo a
    pinned selection."""
    try:
        safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    known = await doc_store.read()
    if index_name not in known:
        return jsonify({"error": f"Ukjent dokumentbank: {index_name}"}), 404

    body = await request.get_json(force=True) or {}
    raw = body.get("query_types")
    if not isinstance(raw, list):
        return jsonify({"error": "Forventet 'query_types' som liste"}), 400

    # Drop anything that no longer exists rather than pinning a dead key.
    available = set(effective_query_types().keys())
    keys, unknown = [], []
    for k in raw:
        if not isinstance(k, str):
            continue
        if k in available:
            if k not in keys:
                keys.append(k)
        else:
            unknown.append(k)

    with settings.index_query_types.lock:
        qt_map = settings.index_query_types.load()
        if keys:
            qt_map[index_name] = keys
        else:
            qt_map.pop(index_name, None)
        settings.index_query_types.save(qt_map)

    return jsonify({"ok": True, "index_name": index_name,
                    "query_types": keys, "ignored": unknown,
                    "using_defaults": not keys})


@bp.post("/admin/indexes")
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
    qt_keys = clean_query_type_keys(body.get("query_types") if isinstance(body, dict) else None)
    try:
        safe_index_name(name)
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
        if name in state.current().jobs.active_builds:
            return state.current().jobs.build_running(name, f"«{name}» er opptatt. Prøv igjen om litt.")
        if len(state.current().jobs.active_builds) >= config.MAX_CONCURRENT_BUILDS:
            return too_busy("byggejobber")
        materialize_job_id = str(uuid.uuid4())
        state.current().jobs.active_builds[name] = materialize_job_id
        state.current().jobs.builds[materialize_job_id] = {
            "status": "running", "events": [], "index_name": name, "mode": "materialize",
        }

    def _create(data):
        if name in data:
            return False, False
        data[name] = cleaned
        return True, True
    created = False
    try:
        created = await doc_store.update(_create)
    finally:
        if not created and materialize_job_id:
            state.current().jobs.active_builds.pop(name, None)
            state.current().jobs.builds.pop(materialize_job_id, None)
    if not created:
        return jsonify({"error": f"Index '{name}' already exists"}), 409

    if qt_keys:
        def _pin_query_types():
            with settings.index_query_types.lock:
                qt_map = settings.index_query_types.load()
                qt_map[name] = qt_keys
                settings.index_query_types.save(qt_map)
        await asyncio.to_thread(_pin_query_types)

    # Seeded URL entries reference live URLs only — materialize them into
    # data/<name>/ as real PDFs so the new index is self-contained (survives the
    # source URL later going 403). Runs as a background job the client can poll.
    if materialize_job_id:
        loop = asyncio.get_event_loop()
        # The bounded build executor, not the default one that to_thread uses.
        st = state.current()
        loop.run_in_executor(st.jobs.build_executor, build.run_materialize_job, st, materialize_job_id, name, loop)

    return jsonify({"ok": True, "name": name, "count": len(cleaned),
                    "query_types": qt_keys, "materialize_job_id": materialize_job_id})


@bp.delete("/admin/indexes")
async def admin_delete_index():
    """Remove a whole dokumentbank: its entries, its built index and its files.

    Irreversible and large in blast radius, so the name has to be given twice —
    `index_name` and a matching `confirm` — which makes an accidental or
    mistargeted call fail instead of wiping the wrong bank.
    """
    name    = request.args.get("index_name", "")
    confirm = request.args.get("confirm", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if confirm != name:
        return jsonify({"error": "Pass confirm=<index_name> matching index_name"}), 400
    running = state.current().jobs.active_builds.get(name)
    if running:
        # The job would put the index (and its blobs) back after the delete.
        return state.current().jobs.build_running(name, f"«{name}» er opptatt med en annen jobb. "
                                    "Vent til den er ferdig før du sletter.")
    # Hold the bank's build slot while deleting, so no build can start on it.
    state.current().jobs.active_builds[name] = DELETING
    try:
        return await _delete_index(name)
    finally:
        if state.current().jobs.active_builds.get(name) == DELETING:
            state.current().jobs.active_builds.pop(name, None)


async def _delete_index(name: str):
    def _drop(data):
        if name not in data:
            return None, False
        entry_count = len(data.get(name) or [])
        data.pop(name, None)
        # Files the remaining banks still point at (seeded copies keep the
        # source bank's filnavn) must survive the delete (audit H5).
        return (entry_count, referenced_real_paths(data)), True
    dropped = await doc_store.update(_drop)
    if dropped is None:
        return jsonify({"error": f"Index '{name}' not found"}), 404
    entry_count, still_used = dropped
    # rmtree on the share, blob deletes and the settings stores: all blocking.
    removed = await asyncio.to_thread(delete_bank_files_and_settings, name, entry_count, still_used)

    # Drop it from the loaded set so /query and /health stop advertising it.
    state.current().indexes.drop(name)

    return jsonify({"ok": True, "name": name, "removed": removed})
