"""A bank's stored files, for viewing or downloading."""
import logging
import os

from quart import Blueprint, jsonify, request, send_file

from server import config
from server.storage import doc_store
from server.storage.doc_store import entry_admin_key
from server.validation import (
    safe_index_name,
)

bp = Blueprint("files", __name__)

# /document/file is the same file as /admin/file, for the source links in an
# analysis: those are read by everyone who runs one, not only by admins.
@bp.get("/admin/file")
@bp.get("/document/file")
async def admin_get_file():
    """Return a document stored for a bank, for viewing or downloading.

    The path never comes from the caller: the entry is looked up by its key in
    the bank, and the resolved file is required to sit inside DATA_DIR. A
    crafted filnavn in the store therefore can't reach outside it either.
    """
    name = request.args.get("index_name", "")
    key = request.args.get("key", "")
    try:
        safe_index_name(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not key:
        return jsonify({"error": "Missing 'key' query param"}), 400

    data = await doc_store.read()
    entries = list(data.get(name) or [])
    entry = next((e for e in entries if entry_admin_key(e) == key), None)
    if entry is None:
        return jsonify({"error": f"Fant ingen oppføring med nøkkel '{key}'"}), 404
    if entry.get("url") and not entry.get("filnavn"):
        # Nothing stored on our side — the source is the web page itself.
        return jsonify({"error": "Denne oppføringen er en nettside, ikke en lagret fil.",
                        "url": entry["url"]}), 409

    from utils.create_lab_vectorindex.ingest_pdfs import _resolve_source_path
    try:
        path = _resolve_source_path(entry.get("filnavn", ""), data_dir=config.DATA_DIR, index_name=name)
    except Exception as e:
        logging.warning("Could not resolve %s: %s", entry.get("filnavn"), e)
        return jsonify({"error": "Kunne ikke finne filen på serveren."}), 404

    real = os.path.realpath(str(path))
    root = os.path.realpath(config.DATA_DIR)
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
