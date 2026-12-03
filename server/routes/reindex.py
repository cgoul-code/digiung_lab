"""Admin: bank builds (reindex) and the ingest manifest."""
import asyncio
import logging
import os
import uuid

from quart import Blueprint, jsonify, request

from server import config, state
from server.errors import too_busy
from server.indexes import registry as index_registry
from server.jobs import build
from server.storage import doc_store
from server.storage.doc_store import entry_admin_key
from server.validation import (
    last_param,
    safe_index_name,
)

bp = Blueprint("reindex", __name__)


@bp.post("/admin/reindex/backfill-manifest")
async def admin_backfill_manifest():
    """Record documents the index already contains as ingested.

    Only ever adds: an entry is marked ingested when the built index actually
    holds nodes for it. Anything genuinely missing stays unbuilt, so this can't
    hide real work by claiming something is done that isn't.
    """
    name = request.args.get("index_name", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    persist_dir = os.path.join(config.INDEX_STORAGE, name)
    if not os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        return jsonify({"error": f"«{name}» har ingen bygget indeks å lese fra."}), 404

    data = await doc_store.read()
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


@bp.get("/admin/reindex/pending")
async def admin_reindex_pending():
    """What an incremental build would change, from the ingest manifest.

    Answers with the entries that have never been read (or were marked for a
    re-read after an edit) and how many manifest keys no longer match anything
    in the list. Keys are returned in the same form the admin list uses, so the
    caller can flag the exact rows.
    """
    name = request.args.get("index_name", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    data = await doc_store.read()
    entries = list(data.get(name, []))

    try:
        from utils.create_lab_vectorindex.ingest_pdfs import _entry_key, _load_processed_doc_ids
        processed = _load_processed_doc_ids(config.INDEX_STORAGE, name)
    except Exception as e:
        logging.warning("Could not read ingest manifest for %s: %s", name, e)
        # Unknown manifest → treat everything as unbuilt rather than claim it's done.
        return jsonify({
            "ok": True, "total": len(entries),
            "to_ingest": [entry_admin_key(e) for e in entries], "to_prune": 0,
        })

    live_keys = {_entry_key(e) for e in entries}
    to_ingest = [entry_admin_key(e) for e in entries if _entry_key(e) not in processed]
    return jsonify({
        "ok": True,
        "total": len(entries),
        "to_ingest": to_ingest,
        "to_prune": len(processed - live_keys),
    })


@bp.post("/admin/reindex")
async def admin_reindex():
    name = request.args.get("index_name", "")
    mode = request.args.get("mode", "incremental")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if mode not in ("incremental", "full"):
        return jsonify({"error": f"Invalid mode: {mode!r} (expected 'incremental' or 'full')"}), 400

    running = state.current().jobs.active_builds.get(name)
    if running:
        return state.current().jobs.build_running(name, f"«{name}» er opptatt med en annen jobb. Vent til den er ferdig.")
    if len(state.current().jobs.active_builds) >= config.MAX_CONCURRENT_BUILDS:
        return too_busy("byggejobber")

    job_id = str(uuid.uuid4())
    state.current().jobs.builds[job_id] = {"status": "running", "events": [], "index_name": name, "mode": mode}
    state.current().jobs.active_builds[name] = job_id

    loop = asyncio.get_event_loop()
    st = state.current()
    loop.run_in_executor(st.jobs.build_executor, build.run_reindex_job, st, job_id, name, loop, mode)
    return jsonify({"job_id": job_id, "mode": mode})


@bp.get("/admin/reindex/<job_id>")
async def admin_reindex_poll(job_id):
    job = state.current().jobs.builds.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    try:
        last = last_param()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    new_events = job["events"][last:]
    return jsonify({
        "status": job["status"],
        "index_name": job.get("index_name"),
        "events": new_events,
        "total": len(job["events"]),
    })
