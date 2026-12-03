"""Deleting a bank's files and settings."""
import logging
import os

import azure_blob
from server import config
from server.storage import settings


def referenced_real_paths(store: dict) -> set[str]:
    """Real paths of every file an entry in `store` points at."""
    from utils.create_lab_vectorindex.ingest_pdfs import _resolve_source_path
    out = set()
    for bank, entries in store.items():
        for e in entries if isinstance(entries, list) else []:
            if isinstance(e, dict) and e.get("filnavn"):
                p = _resolve_source_path(e["filnavn"], data_dir=config.DATA_DIR, index_name=bank)
                out.add(os.path.realpath(str(p)))
    return out


def delete_unreferenced_files(files_dir: str, keep: set[str]) -> list[str]:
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


def delete_bank_files_and_settings(name: str, entry_count: int, still_used: set) -> dict:
    """The blocking half of DELETE /admin/indexes, run in a worker thread."""
    import shutil
    removed = {"entries": entry_count, "index_dir": False, "data_dir": False, "blobs": 0,
               "kept_files": 0}

    # Built index + ingest manifest
    persist_dir = os.path.join(config.INDEX_STORAGE, name)
    if os.path.isdir(persist_dir):
        try:
            shutil.rmtree(persist_dir)
            removed["index_dir"] = True
        except Exception as e:
            logging.error("Could not delete index dir %s: %s", persist_dir, e)

    # Uploaded source files, except those another bank still references
    files_dir = os.path.join(config.DATA_DIR, name)
    kept: list[str] = []
    if os.path.isdir(files_dir):
        try:
            kept = delete_unreferenced_files(files_dir, still_used)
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
        with settings.index_query_types.lock:
            qt_map = settings.index_query_types.load()
            if qt_map.pop(name, None) is not None:
                settings.index_query_types.save(qt_map)
    except Exception as e:
        logging.warning("Could not drop query types for %s: %s", name, e)

    # Display name — a new bank created under the same key starts without it.
    try:
        with settings.bank_labels.lock:
            labels = settings.bank_labels.load()
            if labels.pop(name, None) is not None:
                settings.bank_labels.save(labels)
    except Exception as e:
        logging.warning("Could not drop label for %s: %s", name, e)

    # Skills switched on for it — same reason.
    try:
        with settings.skills.lock:
            skills = settings.skills.load()
            touched = False
            for s in skills.values():
                if name in (s.get("banks") or []):
                    s["banks"] = [b for b in s["banks"] if b != name]
                    touched = True
            if touched:
                settings.skills.save(skills)
    except Exception as e:
        logging.warning("Could not drop skills for %s: %s", name, e)

    return removed
