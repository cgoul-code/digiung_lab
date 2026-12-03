"""The ingest manifest: which entries of a bank a build has already read."""
import logging

from server import config


def forget_ingested_key(name: str, entry: dict) -> dict:
    """Drop one entry's key from the ingest manifest so the next build reads the
    document again and replaces its nodes.

    Deliberately non-destructive: nothing is removed from the vector index here.
    That keeps list edits undoable — the dokumentbank only changes when a build
    runs, and that build both prunes deleted documents and re-reads changed ones.
    """
    result = {"manifest_cleared": False, "error": ""}
    if not entry:
        return result
    try:
        from utils.create_lab_vectorindex.ingest_pdfs import (
            _entry_key, _load_processed_doc_ids, _update_processed_doc_ids, manifest_lock,
        )
        key = _entry_key(entry)
        with manifest_lock(config.INDEX_STORAGE, name):
            if key in _load_processed_doc_ids(config.INDEX_STORAGE, name):
                _update_processed_doc_ids(config.INDEX_STORAGE, name, remove={key})
                result["manifest_cleared"] = True
    except Exception as e:
        logging.warning("Manifest update failed for %s in %s: %s", entry, name, e)
        result["error"] = "Kunne ikke oppdatere manifestet."
    return result
