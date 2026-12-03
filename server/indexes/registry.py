"""The loaded indexes and their load readiness.

Clients poll /health and must wait until state == "ready" before querying.
We never silently fall back to a different index when the requested one is
missing — that would answer from the wrong dataset.
"""
import asyncio
import json
import logging
import os
from typing import Optional

from llama_index.core import StorageContext, load_index_from_storage
from quart import jsonify

import azure_blob
from server import config
from server.indexes.metadata import refresh_loaded_index

NOT_READY_MSG = "Serveren laster fortsatt indekser. Prøv igjen om noen sekunder."


def load_index(persist_dir: str):
    """A built index from disk (blocking)."""
    ctx = StorageContext.from_defaults(persist_dir=persist_dir)
    return load_index_from_storage(ctx)


def doc_store_path_for(persist_dir: str) -> str:
    """The document list an index was built from: its own copy if it has one,
    otherwise the shared document_store.json."""
    local_store = os.path.join(persist_dir, "document_store.json")
    return local_store if os.path.isfile(local_store) else config.DOCUMENT_STORE_PATH


class IndexRegistry:
    """name -> {"index": VectorStoreIndex, "doc_store_path": str}, plus the
    readiness the client polls."""

    def __init__(self):
        self.indexes: dict[str, dict] = {}
        self.readiness: dict = {
            "state":    "loading",   # "loading" | "ready" | "error"
            "expected": [],           # index names we attempt to load (have on-disk data)
            "loaded":   [],           # names successfully loaded into memory
            "failed":   {},           # name -> error string
            "message":  NOT_READY_MSG,
        }

    # ── Readiness ──

    def set_ready_state(self) -> None:
        """Recompute the overall readiness from expected/loaded/failed.

        Ready means: every expected index loaded and at least one index is available.
        """
        readiness = self.readiness
        expected = readiness["expected"]
        loaded   = list(self.indexes)
        readiness["loaded"] = loaded
        if not expected:
            readiness["state"] = "error"
            readiness["message"] = "Ingen indekser funnet å laste."
        elif readiness["failed"]:
            readiness["state"] = "error"
            failed = ", ".join(sorted(readiness["failed"]))
            readiness["message"] = f"Klarte ikke å laste indeks(er): {failed}"
        elif all(n in self.indexes for n in expected):
            readiness["state"] = "ready"
            readiness["message"] = ""
        else:
            readiness["state"] = "loading"
            readiness["message"] = NOT_READY_MSG

    def not_ready_response(self):
        """503 the browser can read — work endpoints reject until indexes are ready."""
        readiness = self.readiness
        return jsonify({
            "error":    "server_not_ready",
            "ready":    False,
            "status":   readiness["state"],
            "message":  readiness["message"],
            "expected": readiness["expected"],
            "loaded":   readiness["loaded"],
            "failed":   readiness["failed"],
        }), 503

    # ── Lookup ──

    def get(self, name: str) -> Optional[dict]:
        return self.indexes.get(name)

    def resolve(self, name: Optional[str]):
        """Return (index_name, entry) for the requested name.

        Strict: when a specific name is requested but not loaded, returns
        (name, None) instead of silently substituting another index — the caller
        turns that into an error. Only when no name is requested do we default to
        the first loaded index.
        """
        indexes = self.indexes
        print(f"[_resolve_index] requested name: {name}, available indexes: {list(indexes)}", flush=True)
        if name:
            if name in indexes:
                print(f"[_resolve_index] resolved to index: {name}", flush=True)
                return name, indexes[name]
            print(f"[_resolve_index] requested index '{name}' not loaded — no fallback", flush=True)
            return name, None
        first = next(iter(indexes), None)
        print(f"[_resolve_index] no index requested → default to first: {first}", flush=True)
        return first, indexes.get(first)

    def index_or_error(self, requested: Optional[str]):
        """Resolve an index while enforcing load readiness.

        Returns (index_name, entry, error) where `error` is a ready-to-return
        response tuple (or None). While indexes are still loading we 503 so the
        client waits; once loading is done we never substitute a different index.
        """
        readiness = self.readiness
        if readiness["state"] == "loading":
            return None, None, self.not_ready_response()
        index_name, entry = self.resolve(requested)
        if entry is None:
            if requested:
                return requested, None, (jsonify({
                    "error":   "index_not_loaded",
                    "ready":   False,
                    "status":  readiness["state"],
                    "message": readiness["message"] or f"Indeksen '{requested}' er ikke tilgjengelig.",
                    "loaded":  list(self.indexes),
                    "failed":  readiness["failed"],
                }), 503)
            return None, None, (jsonify({
                "error":   "no_indexes_loaded",
                "ready":   False,
                "status":  readiness["state"],
                "message": readiness["message"] or "Ingen indekser lastet inn.",
                "loaded":  list(self.indexes),
            }), 503)
        return index_name, entry, None

    # ── Changes ──

    def install(self, name: str, idx, doc_store_path: str) -> None:
        """Put a freshly built index in place and count it as expected, so a
        rebuild can recover a previously failed one."""
        self.indexes[name] = {"index": idx, "doc_store_path": doc_store_path}
        if name not in self.readiness["expected"]:
            self.readiness["expected"].append(name)
        self.readiness["failed"].pop(name, None)
        self.set_ready_state()

    def drop(self, name: str) -> None:
        """Forget a deleted bank, so /query and /health stop advertising it."""
        self.indexes.pop(name, None)
        try:
            if name in self.readiness["expected"]:
                self.readiness["expected"].remove(name)
            self.readiness["failed"].pop(name, None)
            self.set_ready_state()   # recomputes "loaded" from the indexes
        except Exception as e:
            logging.warning("Readiness update failed after deleting %s: %s", name, e)

    # ── Startup load ──

    async def load_all(self) -> None:
        readiness = self.readiness
        index_storage = config.INDEX_STORAGE

        # Pull canonical copy from Azure Blob container before loading from disk
        # (no-op when not in Azure or when CONNECTION_STRING isn't configured).
        if azure_blob.ENABLED:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                azure_blob.bootstrap_download,
                index_storage, config.DATA_DIR, config.DOCUMENT_STORE_PATH,
            )
            # Settings edited at runtime. A deploy overwrites these files with the
            # committed copies, so blob is the canonical source and must win. A blob
            # that doesn't exist yet leaves the local file alone (best-effort).
            for blob_name, local_path in config.SETTINGS_BLOBS:
                await loop.run_in_executor(
                    None, azure_blob.download_file, blob_name, local_path,
                )

        if not os.path.isdir(index_storage):
            print(f"[index] INDEX_STORAGE not found: {index_storage}", flush=True)
            readiness["expected"] = []
            self.set_ready_state()
            return
        print(f"[index] Loading indexes from {index_storage} ...", flush=True)

        # Derive the list of index names from document_store.json keys only
        if os.path.isfile(config.DOCUMENT_STORE_PATH):
            with open(config.DOCUMENT_STORE_PATH, "r", encoding="utf-8") as _f:
                _ds = json.load(_f)
            names = sorted(_ds.keys()) if isinstance(_ds, dict) else []
        else:
            names = []

        print(f"[index] Found index names in document_store.json: {names}", flush=True)

        # Filter to those that actually have a built index on disk
        names = [n for n in names if os.path.isfile(os.path.join(index_storage, n, "docstore.json"))]

        print(f"[index] Indexes with on-disk data: {names}", flush=True)

        # Record which indexes we expect to load so readiness can require them all.
        readiness["expected"] = list(names)
        readiness["failed"] = {}

        if not names:
            print(f"[index] No matching indexes found in {config.DOCUMENT_STORE_PATH} / {index_storage}", flush=True)
            self.set_ready_state()
            return

        loop = asyncio.get_event_loop()
        for name in names:
            persist_dir = os.path.join(index_storage, name)
            doc_store_path = doc_store_path_for(persist_dir)

            def _load(d=persist_dir, n=name, p=doc_store_path):
                print(f"[index] Loading '{n}' from {d} ...", flush=True)
                idx = load_index(d)
                # Labels edited since the last build live in the list, not in the
                # index files — apply them before anything queries this.
                refresh_loaded_index(n, idx, p)
                print(f"[index] '{n}' ready.", flush=True)
                return idx

            try:
                idx = await loop.run_in_executor(None, _load)
                self.indexes[name] = {"index": idx, "doc_store_path": doc_store_path}
                readiness["failed"].pop(name, None)
            except Exception as e:
                logging.error("[index] FAILED to load '%s': %s", name, e, exc_info=True)
                readiness["failed"][name] = "Kunne ikke laste indeksen."
            # Update readiness incrementally so /health reflects progress.
            self.set_ready_state()

        self.set_ready_state()
        print(f"[index] Loaded {len(self.indexes)} index(es): {list(self.indexes)} — state={readiness['state']}", flush=True)

    async def load_all_guarded(self) -> None:
        """Run the loader and ensure readiness never gets stuck on "loading"."""
        try:
            await self.load_all()
        except Exception as e:
            logging.error("Index loading crashed: %s", e, exc_info=True)
            self.readiness["state"] = "error"
            self.readiness["message"] = "Indekslasting feilet."
