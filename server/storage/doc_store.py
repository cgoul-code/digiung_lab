"""document_store.json: the list of documents per bank, {bank: [entry, ...]}.

The file is shared with the materialize job and the ingest pipeline; every
writer holds LOCK for its whole read-modify-write (see json_store).
"""
import asyncio
import json
import os
from typing import Optional

import azure_blob
from server import config
from server.storage import json_store

# Shared with materialize_sources and the reindex job (see json_store).
LOCK = json_store.DOC_STORE_LOCK


def read_entries(doc_store_path: str, index_name: str) -> list[dict]:
    """Load entries for a given index from document_store.json.
    Supports legacy flat-list format and new dict-of-lists format:
      {"IndexName": [...], "OtherIndex": [...]}
    """
    with open(doc_store_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    # Never another bank's entries: a bank missing from the store has none.
    entries = data.get(index_name) if index_name else None
    return entries if isinstance(entries, list) else []


def active_filenames(index_name: str) -> Optional[list[str]]:
    """Return the list of filenames currently in document_store.json for an index.
    Returns None if the index isn't tracked in JSON at all (no restriction applied);
    returns [] if the index is tracked but has no entries (block all chunks)."""
    try:
        with open(config.DOCUMENT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or index_name not in data:
        return None
    entries = data.get(index_name, [])
    valid = []
    for e in entries:
        if e.get("url"):
            valid.append(e["url"])
        elif e.get("filnavn"):
            valid.append(os.path.basename(e["filnavn"].replace("\\", os.sep)))
    return valid


def load() -> dict:
    if not os.path.isfile(config.DOCUMENT_STORE_PATH):
        return {}
    with open(config.DOCUMENT_STORE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def save(data: dict) -> None:
    json_store.write_json(config.DOCUMENT_STORE_PATH, data)
    # Mirror to blob (no-op outside Azure)
    azure_blob.upload_document_store(config.DOCUMENT_STORE_PATH)


def load_locked() -> dict:
    with LOCK:
        return load()


async def read() -> dict:
    """document_store.json, read in a worker thread: it lives on the SMB share,
    and the lock may be held by a job thread, so neither belongs on the event
    loop (audit H7)."""
    return await asyncio.to_thread(load_locked)


async def update(fn):
    """Run fn(data) -> result under the store lock in a worker thread, on a
    fresh read. fn mutates `data` in place and returns (result, changed); the
    store is written only when changed is true."""
    def _work():
        with LOCK:
            data = load()
            result, changed = fn(data)
            if changed:
                save(data)
            return result
    return await asyncio.to_thread(_work)


def entry_admin_key(entry: dict) -> str:
    return entry.get("url") or entry.get("filnavn") or ""
