"""Adding an entry to a bank (POST /admin/entries), under the store lock."""
import os

import azure_blob
from server import config
from server.ingest.manifest import forget_ingested_key
from server.storage import doc_store
from server.storage.doc_store import entry_admin_key


def remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def same_file_entry(entries: list, real_path: str, bank: str):
    """Index of the entry whose stored file is `real_path`, if any. Catches an
    upload that would land on a file an entry with a differently spelled key
    (relative vs absolute filnavn) already uses."""
    from utils.create_lab_vectorindex.ingest_pdfs import _resolve_source_path
    for i, e in enumerate(entries):
        if e.get("filnavn"):
            p = _resolve_source_path(e["filnavn"], data_dir=config.DATA_DIR, index_name=bank)
            if os.path.realpath(str(p)) == real_path:
                return i
    return None


def add_entry_locked(name, entry, replace_key, overwrite, upload_tmp, dest_path):
    """The store half of POST /admin/entries; caller holds doc_store.LOCK.
    Returns (payload, status): it runs in a worker thread.
    An upload waits at `upload_tmp` and is moved onto `dest_path` only once the
    entry is accepted, so a rejected upload never touches the existing file."""

    def _commit_upload():
        if upload_tmp:
            os.replace(upload_tmp, dest_path)
            # Mirror to blob (no-op outside Azure)
            azure_blob.upload_data_file(dest_path, name, os.path.basename(dest_path))

    data = doc_store.load()
    entries = list(data.get(name, []))
    new_key = entry_admin_key(entry)

    def _conflict(skip_idx=None):
        """Index of another entry with the same key or, for an upload, the same file."""
        for i, e in enumerate(entries):
            if i != skip_idx and new_key and entry_admin_key(e) == new_key:
                return i
        if upload_tmp and os.path.exists(dest_path):
            i = same_file_entry(entries, os.path.realpath(dest_path), name)
            if i is not None and i != skip_idx:
                return i
        return None

    def _duplicate(idx):
        key = entry_admin_key(entries[idx])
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
                        if entry_admin_key(e) == replace_key), None)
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
        doc_store.save(data)
        # The replaced source is gone from the list — the next build prunes
        # its nodes and reads the replacement.
        purge = forget_ingested_key(name, old)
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
        doc_store.save(data)
        # The file on disk was just replaced. Clearing the manifest key makes
        # the next build read the new document instead of skipping it as
        # already ingested; the build replaces its nodes.
        purge = forget_ingested_key(name, old)
        return {"ok": True, "entry": entry, "replaced_key": entry_admin_key(old), "purged": purge}, 200

    _commit_upload()
    entries.append(entry)
    data[name] = entries
    doc_store.save(data)
    return {"ok": True, "entry": entry}, 200
