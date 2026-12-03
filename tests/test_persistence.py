"""Locked, atomic writes of the persisted JSON stores (audit H3, H4 manifest
half): no lost updates from the materialize job or a running build."""
import json
import os
import socket
import threading

import pytest
import responses

from server.ingest.manifest import forget_ingested_key
from server.storage import doc_store, json_store
import utils.create_lab_vectorindex.ingest_pdfs as ingest_pdfs
import utils.create_lab_vectorindex.materialize_sources as materialize
from tests.conftest import BANK, read_store, write_store
from tests.pdf_fixtures import make_pdf
from server import config


# ── json_store ────────────────────────────────────────────────────────────────

def test_write_json_is_atomic_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / "s.json"
    json_store.write_json(str(path), {"a": 1})
    with pytest.raises(TypeError):
        json_store.write_json(str(path), {"bad": object()})
    assert json.loads(path.read_text()) == {"a": 1}
    assert os.listdir(tmp_path) == ["s.json"]


def test_concurrent_read_modify_write_loses_nothing(tmp_path):
    path = str(tmp_path / "counter.json")
    json_store.write_json(path, [])

    def worker(n):
        for i in range(25):
            with json_store.lock_for(path):
                data = json_store.read_json(path)
                data.append(f"{n}-{i}")
                json_store.write_json(path, data)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(json_store.read_json(path)) == 100


def test_server_uses_shared_doc_store_lock(qs):
    assert doc_store.LOCK is json_store.DOC_STORE_LOCK


# ── materialize: no lost updates ─────────────────────────────────────────────

@pytest.fixture
def public_dns(monkeypatch):
    def getaddrinfo(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", port or 0))]
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@responses.activate
def test_materialize_keeps_edits_made_during_download(paths, public_dns):
    """While the job downloads, an admin edits the URL entry, adds an entry and
    creates another bank. The job's final write must keep all of it."""
    url = "https://public.example/rapport.pdf"
    write_store(paths, {"b": [{"tittel": "Gammel", "url": url},
                              {"tittel": "Fil", "filnavn": "data/b/f.pdf"}]})

    def during_download(request):
        with json_store.DOC_STORE_LOCK:
            store = read_store(paths)
            store["b"][0]["tittel"] = "Redigert"
            store["b"][0]["segment"] = "Nytt"
            store["b"].append({"tittel": "Lagt til", "filnavn": "data/b/ny.pdf"})
            store["annen"] = [{"tittel": "X", "filnavn": "data/annen/x.pdf"}]
            json_store.write_json(str(paths.document_store), store)
        return 200, {"Content-Type": "application/pdf"}, make_pdf(["PDF"])

    responses.add_callback(responses.GET, url, callback=during_download)
    summary = materialize.materialize_index(str(paths.document_store), "b", str(paths.data_dir),
                                            push_blob=False)
    assert summary["converted"] == 1
    store = read_store(paths)
    assert store["annen"] == [{"tittel": "X", "filnavn": "data/annen/x.pdf"}]
    first = store["b"][0]
    assert first["tittel"] == "Redigert" and first["segment"] == "Nytt"
    assert first["kilde_url"] == url and "url" not in first
    assert first["filnavn"].startswith("data/b/")
    assert [e["tittel"] for e in store["b"]] == ["Redigert", "Fil", "Lagt til"]


@responses.activate
def test_materialize_does_not_resurrect_deleted_entry(paths, public_dns):
    url = "https://public.example/slettes.pdf"
    write_store(paths, {"b": [{"tittel": "Slettes", "url": url}]})

    def during_download(request):
        json_store.write_json(str(paths.document_store), {"b": []})
        return 200, {"Content-Type": "application/pdf"}, make_pdf(["PDF"])

    responses.add_callback(responses.GET, url, callback=during_download)
    materialize.materialize_index(str(paths.document_store), "b", str(paths.data_dir), push_blob=False)
    assert read_store(paths) == {"b": []}


# ── ingest manifest: a key cleared during a build stays cleared ──────────────

def test_manifest_key_cleared_during_build_is_not_written_back(qs, paths, seeded_bank):
    storage = config.INDEX_STORAGE
    ingest_pdfs.run_incremental_ingest(storage=storage, name=BANK, document_store_path=config.DOCUMENT_STORE_PATH,
                                       data_dir=config.DATA_DIR, check_urls=False)
    first, second = read_store(paths)[BANK]
    assert len(ingest_pdfs._load_processed_doc_ids(storage, BANK)) == 2

    # A third document, then a build during which the admin edits the first
    # one (which clears its manifest key so the next build re-reads it).
    (paths.data_dir / BANK / "tredje.pdf").write_bytes(make_pdf(["Tredje dokument"]))
    store = read_store(paths)
    store[BANK].append({"tittel": "Tredje", "filnavn": f"data/{BANK}/tredje.pdf"})
    write_store(paths, store)

    def on_progress(ev):
        if ev["event"] == "doc_start":
            assert forget_ingested_key(BANK, first)["manifest_cleared"]

    ingest_pdfs.run_incremental_ingest(storage=storage, name=BANK, document_store_path=config.DOCUMENT_STORE_PATH,
                                       data_dir=config.DATA_DIR, check_urls=False, on_progress=on_progress)
    keys = ingest_pdfs._load_processed_doc_ids(storage, BANK)
    assert ingest_pdfs._entry_key(first) not in keys
    assert ingest_pdfs._entry_key(second) in keys
    assert len(keys) == 2


# ── The event loop is not blocked by the store lock (audit H7) ───────────────

async def test_handlers_wait_for_store_lock_off_the_event_loop(client, qs, seeded_bank):
    import asyncio
    import time

    holding = threading.Event()
    released_at = []

    def hold_lock():
        with json_store.DOC_STORE_LOCK:
            holding.set()
            time.sleep(0.5)
            released_at.append(time.monotonic())

    holder = threading.Thread(target=hold_lock)
    holder.start()
    holding.wait()
    pending = [asyncio.create_task(client.get(f"/admin/entries?index_name={seeded_bank}")),
               asyncio.create_task(client.put(f"/admin/entries?index_name={seeded_bank}&key=x", json={}))]
    await asyncio.sleep(0.05)  # both handlers are now waiting for the lock
    assert (await client.get("/health")).status_code == 200
    health_done = time.monotonic()
    resp, put = await asyncio.gather(*pending)
    holder.join()
    assert health_done < released_at[0], "the event loop was blocked while the lock was held"
    assert resp.status_code == 200 and put.status_code == 404


# ── ingest outside the server configures its models ──────────────────────────

def test_ingest_configures_the_embedding_model_when_unset(qs, paths, seeded_bank, monkeypatch):
    """A caller that skipped configure_models() must not fall back to
    LlamaIndex's default OpenAI embedding."""
    from llama_index.core import Settings
    from tests.conftest import HashEmbedding

    configured = []

    def fake_configure():
        configured.append(True)
        Settings.embed_model = HashEmbedding()
    monkeypatch.setattr(ingest_pdfs, "configure_models", fake_configure)

    monkeypatch.setattr(Settings, "_embed_model", HashEmbedding())  # already set: left alone
    ingest_pdfs.ensure_models()
    assert configured == []

    monkeypatch.setattr(Settings, "_embed_model", None)
    ingest_pdfs.run_incremental_ingest(storage=config.INDEX_STORAGE, name=BANK,
                                       document_store_path=config.DOCUMENT_STORE_PATH,
                                       data_dir=config.DATA_DIR, check_urls=False)
    assert configured == [True]
    assert len(ingest_pdfs._load_processed_doc_ids(config.INDEX_STORAGE, BANK)) == 2
