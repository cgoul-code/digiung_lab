"""Admin: a bank's document list (entries), reports across banks, URL fetch
and metadata derivation."""
import asyncio
import logging
import os
import re
import uuid

from quart import Blueprint, Response, jsonify, request

import net_guard
from server import config, state
from server.indexes.metadata import pages_per_entry, refresh_index_metadata
from server.ingest.derive import derive_metadata_from_entry, derive_metadata_from_file
from server.storage import doc_store
from server.storage.doc_store import entry_admin_key
from server.storage.entries import add_entry_locked, remove_quietly
from server.validation import (
    check_upload_ext,
    files_dir_for,
    safe_filename,
    safe_index_name,
    validate_json_filnavn,
)

bp = Blueprint("admin_entries", __name__)


@bp.get("/admin/reports")
async def admin_list_all_reports():
    """List every unique report across all indexes, so a new index can be seeded
    from existing ones. Deduped by url or filename; records which indexes use it."""
    data = await doc_store.read()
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


@bp.get("/admin/fetch-url")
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
                               max_bytes=config.FETCH_URL_MAX_BYTES)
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


@bp.post("/admin/derive-metadata")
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
        data = await doc_store.read()
        entries = list(data.get(index_name, []))
        entry = next((e for e in entries if entry_admin_key(e) == key), None)
        if entry is None:
            return jsonify({"error": f"Fant ingen oppføring med nøkkel '{key}'"}), 404
        try:
            meta = await loop.run_in_executor(None, derive_metadata_from_entry,
                                              state.current().llm.extract, entry, index_name)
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
        fname = safe_filename(uploaded.filename or "")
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
        meta = await loop.run_in_executor(None, derive_metadata_from_file,
                                          state.current().llm.extract, tmp_path, fname)
    except Exception as e:
        logging.warning("derive-metadata failed for %s: %s", fname, e, exc_info=True)
        return jsonify({"error": "Kunne ikke avlede metadata."}), 502
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return jsonify({"ok": True, "metadata": meta})


@bp.get("/admin/entries/stats")
async def admin_entry_stats():
    """Pages per document in one dokumentbank, for the admin list's summary.

    Keyed the way the list keys its rows, so a filtered list can add up only
    what it shows."""
    name = request.args.get("index_name", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    data = await doc_store.read()
    entries = list(data.get(name, []))

    pages: dict = {}
    holder = state.current().indexes.get(name)
    if holder and entries:
        loop = asyncio.get_event_loop()
        pages = await loop.run_in_executor(None, pages_per_entry, holder["index"], entries)

    return jsonify({
        "index_name": name,
        "documents": len(entries),
        "pages": pages,
        # False when the bank isn't loaded here: no counts, rather than zeroes.
        "index_loaded": bool(holder),
    })


@bp.get("/admin/entries")
async def admin_list_entries():
    name = request.args.get("index_name", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    data = await doc_store.read()
    entries = list(data.get(name, []))
    return jsonify({"index_name": name, "entries": entries})


@bp.post("/admin/entries")
async def admin_add_entry():
    name = request.args.get("index_name", "")
    try:
        safe_index_name(name)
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
            fname = safe_filename(uploaded.filename or "")
            check_upload_ext(fname)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        dest_dir = files_dir_for(name)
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
            remove_quietly(upload_tmp)
            return jsonify({"error": "Filen ble ikke lagret."}), 500
        if not os.path.isfile(upload_tmp) or os.path.getsize(upload_tmp) == 0:
            remove_quietly(upload_tmp)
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
            validate_json_filnavn(body.get("filnavn") or "")
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        entry = body

    try:
        def _work():
            with doc_store.LOCK:
                return add_entry_locked(name, entry, replace_key, overwrite, upload_tmp, dest_path)
        payload, status = await asyncio.to_thread(_work)
        return jsonify(payload), status
    finally:
        if upload_tmp:
            remove_quietly(upload_tmp)


@bp.put("/admin/entries")
async def admin_update_entry():
    name = request.args.get("index_name", "")
    key  = request.args.get("key", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not key:
        return jsonify({"error": "Missing 'key' query param"}), 400

    body = await request.get_json(force=True) or {}

    def _update(data):
        entries = list(data.get(name, []))
        for i, e in enumerate(entries):
            if entry_admin_key(e) == key:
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
    updated = await doc_store.update(_update)
    if updated is None:
        return jsonify({"error": "Entry not found"}), 404

    # The edit changed labels, not text: the loaded index only needs its copy of
    # them rewritten, which takes effect at once. No re-reading, no embeddings,
    # and the document stays built. An index not loaded here picks the labels up
    # when it loads.
    nodes = 0
    holder = state.current().indexes.get(name)
    if holder:
        loop = asyncio.get_event_loop()
        nodes = await loop.run_in_executor(
            None, refresh_index_metadata, name, holder["index"], [updated])
    return jsonify({"ok": True, "entry": updated, "nodes_updated": nodes})


@bp.delete("/admin/entries")
async def admin_delete_entry():
    name = request.args.get("index_name", "")
    key  = request.args.get("key", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not key:
        return jsonify({"error": "Missing 'key' query param"}), 400

    def _delete(data):
        entries = list(data.get(name, []))
        remaining = [e for e in entries if entry_admin_key(e) != key]
        if len(remaining) == len(entries):
            return False, False
        data[name] = remaining
        return True, True
    if not await doc_store.update(_delete):
        return jsonify({"error": "Entry not found"}), 404

    # Nothing to do to the index here: the next build notices the entry is gone
    # from the list and prunes its nodes. That keeps the delete undoable.
    return jsonify({"ok": True, "removed_key": key})
