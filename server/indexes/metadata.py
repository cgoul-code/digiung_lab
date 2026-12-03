"""Document labels on the nodes of a loaded index.

What a document is, as opposed to what it says (title, publisher, year, ...),
is carried on every node as labels — /query filters on them and the views show
them — and none of them is an embedding, so they can be rewritten on a built
index without rebuilding it.
"""
import logging

from server.storage import doc_store
from server.storage.doc_store import entry_admin_key

# What a document is, as opposed to what it says. These are carried on every
# node as labels — /query filters on them and the views show them — and none of
# them is an embedding, so they can be rewritten on a built index.
NODE_META_FIELDS = (
    "tittel", "publisert_arstall", "publisert_av", "type_kilde", "malgruppe",
    "antall_deltakere", "segment", "dokumentkategori", "oppsummering",
    "kilde_url", "kilde_type",
)


def _meta_values(entry: dict) -> dict:
    """An entry's labels, normalised the way ingest writes them."""
    return {
        f: entry.get(f) if f == "publisert_arstall" else (entry.get(f) or "")
        for f in NODE_META_FIELDS
    }


def _path_variants(value: str) -> set[str]:
    """A path or URL as the other side may spell it: ingest stores an absolute
    source_file and a bare filename, the list stores a relative path."""
    v = (value or "").strip().replace("\\", "/")
    if not v:
        return set()
    return {v, v.rsplit("/", 1)[-1]}


def _entry_node_keys(entry: dict) -> set[str]:
    return _path_variants(entry.get("url") or "") | _path_variants(entry.get("filnavn") or "")


def _node_keys(meta: dict) -> set[str]:
    keys = set()
    for field in ("filename", "source_file", "url"):
        keys |= _path_variants(meta.get(field) if isinstance(meta.get(field), str) else "")
    return keys


def refresh_index_metadata(name: str, idx, entries: list[dict]) -> int:
    """Write the document list's labels onto the nodes of a loaded index.

    Called on load and after an edit. Nothing is persisted: the list is the
    source of truth and this runs again on every load, so the index files only
    catch up when the document is next built — which no one sees, because no
    query reads them without going through here first.
    """
    by_key: dict[str, dict] = {}
    for entry in entries or []:
        values = _meta_values(entry)
        for key in _entry_node_keys(entry):
            by_key[key] = values
    if not by_key:
        return 0

    docstore = idx.storage_context.docstore
    vec_data = getattr(getattr(idx, "vector_store", None), "_data", None)
    vec_meta = getattr(vec_data, "metadata_dict", None)

    changed = []
    for node_id, node in list(docstore.docs.items()):
        meta = node.metadata or {}
        values = next((by_key[k] for k in _node_keys(meta) if k in by_key), None)
        if values is None or all(meta.get(f) == v for f, v in values.items()):
            continue
        node.metadata.update(values)
        changed.append(node)
        if isinstance(vec_meta, dict) and isinstance(vec_meta.get(node_id), dict):
            vec_meta[node_id].update(values)

    if changed:
        docstore.add_documents(changed, allow_update=True)
        print(f"[meta] '{name}': refreshed labels on {len(changed)} node(s)", flush=True)
    return len(changed)


def refresh_loaded_index(name: str, idx, doc_store_path: str) -> None:
    """Best-effort: stale labels are cosmetic, a failed index load is not."""
    try:
        refresh_index_metadata(name, idx, doc_store.read_entries(doc_store_path, name))
    except Exception as e:
        logging.warning("Metadata refresh failed for %s: %s", name, e)


def pages_per_entry(idx, entries: list[dict]) -> dict:
    """The highest page number each entry's nodes mention, by admin key.

    One pass over the nodes, which are already in memory — the same walk the
    metadata refresh makes, and cheap enough to do on request.
    """
    by_key = {}
    for entry in entries:
        admin_key = entry_admin_key(entry)
        if not admin_key:
            continue
        for k in _entry_node_keys(entry):
            by_key[k] = admin_key

    out: dict[str, int] = {}
    if not by_key:
        return out
    for node in idx.storage_context.docstore.docs.values():
        meta = node.metadata or {}
        admin_key = next((by_key[k] for k in _node_keys(meta) if k in by_key), None)
        if admin_key is None:
            continue
        try:
            page = int(str(meta.get("page_label") or meta.get("page") or "").strip())
        except (TypeError, ValueError):
            continue
        if page > out.get(admin_key, 0):
            out[admin_key] = page
    return out
