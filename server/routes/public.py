"""Public read-only endpoints: health, the bank list, labels, query types,
filter options."""
import asyncio
import json
import logging
import os

from quart import Blueprint, jsonify, request

from server import config, state
from server.analysis.query_types import effective_query_types
from server.retrieval.filters import FILTERABLE_FIELDS
from server.storage import settings

bp = Blueprint("public", __name__)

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


@bp.get("/document-store/filter-options")
async def document_store_filter_options():
    """
    Returns unique dropdown options derived from the index's document_store.json.
    Pass ?index_name=<name> to target a specific index.
    Uses the requested name as-is — does NOT fall back to another loaded index,
    which would silently mix in entries from a different dataset.
    """
    req_index = (request.args.get("index_name") or "").strip()
    # Prefer the per-index doc_store_path when the index is loaded, otherwise the global one.
    entry = state.current().indexes.indexes.get(req_index) if req_index else None
    doc_store_path = entry["doc_store_path"] if entry else config.DOCUMENT_STORE_PATH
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


@bp.get("/health")
async def health():
    """Readiness probe. Always 200 — the body's `ready` flag tells the client
    whether all indexes finished loading. Work endpoints still 503 until ready."""
    return jsonify({
        "status":         state.current().indexes.readiness["state"],
        "ready":          state.current().indexes.readiness["state"] == "ready",
        "message":        state.current().indexes.readiness["message"],
        "expected":       state.current().indexes.readiness["expected"],
        "loaded":         state.current().indexes.readiness["loaded"],
        "failed":         state.current().indexes.readiness["failed"],
        "indexes_loaded": list(state.current().indexes.indexes),  # back-compat
        # Missing path settings in Azure (empty when the config is sound).
        "config_warnings": config.CONFIG_WARNINGS,
    })


@bp.get("/indexes")
async def list_indexes():
    if not os.path.isfile(config.DOCUMENT_STORE_PATH):
        return jsonify([])
    def _load():
        with open(config.DOCUMENT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sorted(data.keys()) if isinstance(data, dict) else []
    loop = asyncio.get_event_loop()
    try:
        return jsonify(await loop.run_in_executor(None, _load))
    except Exception:
        return jsonify([])


@bp.get("/query-types")
async def query_types():
    return jsonify(effective_query_types())


@bp.get("/index/info")
async def index_info():
    if not state.current().indexes.indexes:
        return jsonify({"error": "No indexes loaded yet"}), 503
    result = {}
    for name, entry in state.current().indexes.indexes.items():
        try:
            doc_count = len(entry["index"].docstore.docs)
        except Exception:
            doc_count = -1
        result[name] = {"document_chunks": doc_count}
    return jsonify({
        "indexes":           result,
        "filterable_fields": sorted(FILTERABLE_FIELDS),
    })


# Not under /admin: everyone who picks a bank sees its name.
@bp.get("/bank-labels")
async def bank_labels():
    """Display names as {index_name: label}. A bank without one shows its key."""
    with settings.bank_labels.lock:
        return jsonify(settings.bank_labels.load())
