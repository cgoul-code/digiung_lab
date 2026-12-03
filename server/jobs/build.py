"""Bank builds, run on the build executor: reindex (ingest + reload) and
materialize (fetch URL entries as PDFs).

Both stream events into their entry in JobRegistry.builds and release the
bank's build slot when they finish. The handler passes in the AppState it
started the job on, so a job never looks the state up from its thread.
"""
import asyncio
import datetime
import logging
import os

import azure_blob
from server import config
from server.indexes import registry as index_registry
from server.indexes.metadata import refresh_loaded_index
from server.storage import doc_store


def run_materialize_job(st, job_id: str, name: str, loop: asyncio.AbstractEventLoop):
    """Download every URL entry of `name` into data/<name>/ as a real PDF and
    rewrite it to a file entry, so the index no longer depends on the live URL.
    Streams events into JobRegistry.builds[job_id] (same shape as a reindex job)."""
    jobs = st.jobs
    job = jobs.builds[job_id]
    failed = False

    def _emit(ev):
        nonlocal failed
        ev = dict(ev)
        ev["ts"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if ev.get("event") == "error":
            failed = True
        loop.call_soon_threadsafe(job["events"].append, ev)

    def _finish():
        # Final status and the bank's build slot change together (see
        # run_reindex_job), so a client can start the build right after.
        job["status"] = "error" if failed else "done"
        if jobs.active_builds.get(name) == job_id:
            jobs.active_builds.pop(name, None)

    try:
        from utils.create_lab_vectorindex.materialize_sources import materialize_index
        # materialize_index emits its own terminal "done" event via on_progress.
        materialize_index(
            document_store_path=config.DOCUMENT_STORE_PATH,
            index_name=name,
            data_dir=config.DATA_DIR,
            dry_run=False,
            push_blob=True,
            on_progress=_emit,
        )
    except (Exception, SystemExit) as e:  # materialize_index exits on an unknown bank
        logging.error("Materialize job %s failed: %s", job_id, e, exc_info=True)
        _emit({"event": "error", "message": "Kunne ikke hente kildene. Detaljer står i serverloggen."})
    finally:
        loop.call_soon_threadsafe(_finish)


def run_reindex_job(st, job_id: str, name: str, loop: asyncio.AbstractEventLoop, mode: str = "incremental"):
    """Run ingest_pdfs.run_incremental_ingest and stream events into JobRegistry.builds[job_id].

    mode:
      "incremental" — only ingest new entries (default)
      "full"        — delete existing index + manifest first, then ingest everything
    """
    jobs = st.jobs
    job = jobs.builds[job_id]
    failed = False

    def _emit(ev):
        nonlocal failed
        ev = dict(ev)
        ev["ts"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if ev.get("event") == "error":
            failed = True
        loop.call_soon_threadsafe(job["events"].append, ev)

    def _finish():
        # The status changes only here, after the reload and the blob upload:
        # ingest's own "done" event comes before the new index is in memory.
        # The bank's build slot is released in the same step, so a client that
        # sees the final status can start the next build straight away.
        job["status"] = "error" if failed else "done"
        if jobs.active_builds.get(name) == job_id:
            jobs.active_builds.pop(name, None)

    try:
        build_bank(st, name, mode, _emit)
    except Exception as e:
        logging.error("Reindex job %s failed: %s", job_id, e, exc_info=True)
        from utils.create_lab_vectorindex.ingest_pdfs import public_error_message
        _emit({"event": "error", "message": public_error_message(e)})
    finally:
        loop.call_soon_threadsafe(_finish)


def build_bank(st, name: str, mode: str, _emit) -> None:
    """The body of a reindex job: clear (full), sync, ingest, reload, upload."""
    # Lazy import to avoid heavy startup cost
    from utils.create_lab_vectorindex.ingest_pdfs import run_incremental_ingest

    if mode == "full":
        import shutil
        persist_dir = os.path.join(config.INDEX_STORAGE, name)
        if os.path.isdir(persist_dir):
            shutil.rmtree(persist_dir)
            _emit({"event": "cleared", "message": f"Deleted local index for '{name}'"})
        # Also clear blob copy so old chunks don't linger (no-op outside Azure)
        try:
            removed = azure_blob.delete_prefix(f"{name}/")
            if removed:
                _emit({"event": "cleared", "message": f"Deleted {removed} blobs under {name}/"})
        except Exception as e:
            logging.warning("Blob cleanup failed for %s: %s", name, e)
            _emit({"event": "cleared_failed", "message": "Kunne ikke slette blob-kopien av indeksen."})

    # Pull the latest document_store.json + data files from blob so freshly
    # materialized entries and their PDFs are available without an app
    # restart (no-op outside Azure).
    if azure_blob.ENABLED:
        try:
            with doc_store.LOCK:
                azure_blob.download_file("document_store.json", config.DOCUMENT_STORE_PATH)
            pulled = azure_blob.download_prefix(f"data/{name}/", os.path.join(config.DATA_DIR, name))
            if pulled:
                _emit({"event": "synced", "message": f"Pulled {pulled} data file(s) from blob"})
        except Exception as e:
            logging.warning("Blob pre-sync failed for %s: %s", name, e)
            _emit({"event": "sync_failed", "message": "Kunne ikke hente filer fra blob."})

    run_incremental_ingest(
        storage=config.INDEX_STORAGE,
        name=name,
        document_store_path=config.DOCUMENT_STORE_PATH,
        on_progress=_emit,
        data_dir=config.DATA_DIR,
    )

    # If nothing was ingested, no index exists on disk — report clearly
    # instead of crashing the reload with a FileNotFoundError.
    persist_dir = os.path.join(config.INDEX_STORAGE, name)
    if not os.path.isfile(os.path.join(persist_dir, "docstore.json")):
        _emit({"event": "error", "message": (
            f"Ingen dokumenter ble indeksert for '{name}' — alle kilder feilet "
            f"eller var tomme (se advarsler over). Indeksen ble ikke opprettet."
        )})
        return

    # The bank may have been removed from the list meanwhile (the API refuses
    # a delete during a build, but the store can change by other means). Then
    # don't put its index back in memory or in blob.
    with doc_store.LOCK:
        still_listed = name in doc_store.load()
    if not still_listed:
        _emit({"event": "error", "message": f"Dokumentbanken «{name}» ble slettet under byggingen."})
        return

    # Reload the in-memory index so /query sees new content immediately
    try:
        idx = index_registry.load_index(persist_dir)
        doc_store_path = index_registry.doc_store_path_for(persist_dir)
        refresh_loaded_index(name, idx, doc_store_path)
        # Also refreshes readiness, so a reindex can recover a previously-failed index.
        st.indexes.install(name, idx, doc_store_path)
        _emit({"event": "reload", "message": f"In-memory index '{name}' reloaded"})
    except Exception as e:
        logging.error("Failed to reload index %s after reindex: %s", name, e, exc_info=True)
        _emit({"event": "reload_failed", "message": "Kunne ikke laste den nye indeksen inn i minnet."})

    # Mirror the updated index files back to blob (no-op outside Azure)
    try:
        uploaded = azure_blob.upload_index_dir(config.INDEX_STORAGE, name)
        if uploaded:
            _emit({"event": "blob_upload", "message": f"Uploaded {uploaded} index files to blob"})
    except Exception as e:
        logging.error("Blob upload failed for index %s: %s", name, e, exc_info=True)
        _emit({"event": "blob_upload_failed", "message": "Kunne ikke laste opp indeksen til blob."})
