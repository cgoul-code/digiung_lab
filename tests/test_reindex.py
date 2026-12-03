"""Characterization: build jobs (/admin/reindex*) with the fake embedding."""
import asyncio
import io
import json

from werkzeug.datastructures import FileStorage

from tests.conftest import DOCS, poll_build
from tests.pdf_fixtures import make_pdf
from server import config
from server.state import current as current_state
from server.indexes import registry as index_registry
from server.jobs.registry import DELETING


def event_names(job: dict) -> list[str]:
    return [e["event"] for e in job["events"]]


async def start(client, bank, mode=None) -> str:
    url = f"/admin/reindex?index_name={bank}" + (f"&mode={mode}" if mode else "")
    resp = await client.post(url)
    assert resp.status_code == 200
    body = await resp.get_json()
    assert set(body) == {"job_id", "mode"}
    assert body["mode"] == (mode or "incremental")
    return body["job_id"]


async def test_reindex_lifecycle(client, qs, paths, seeded_bank):
    # Not built yet: everything is pending, /skill/query has nothing to answer from.
    pending = await (await client.get(f"/admin/reindex/pending?index_name={seeded_bank}")).get_json()
    assert pending == {"ok": True, "total": 2, "to_ingest": [f"data/{seeded_bank}/{d['file']}" for d in DOCS],
                       "to_prune": 0}

    job_id = await start(client, seeded_bank)
    job = await poll_build(client, job_id)
    assert job["status"] == "done", job
    assert job["index_name"] == seeded_bank
    assert event_names(job) == ["start", "doc_start", "doc_done", "doc_start", "doc_done",
                                "saved", "done", "reload"]
    assert all("ts" in e for e in job["events"])
    assert job["total"] == len(job["events"])

    # ?last=N returns only newer events.
    tail = await (await client.get(f"/admin/reindex/{job_id}?last=6")).get_json()
    assert event_names(tail) == ["done", "reload"]

    # Persisted, loaded into memory and recorded in the manifest.
    assert (paths.index_storage / seeded_bank / "docstore.json").is_file()
    assert seeded_bank in current_state().indexes.indexes
    health = await (await client.get("/health")).get_json()
    assert health["ready"] is True and health["loaded"] == [seeded_bank]
    pending = await (await client.get(f"/admin/reindex/pending?index_name={seeded_bank}")).get_json()
    assert pending == {"ok": True, "total": 2, "to_ingest": [], "to_prune": 0}

    # A second incremental build skips both documents.
    job = await poll_build(client, await start(client, seeded_bank))
    assert event_names(job) == ["start", "skip", "skip", "done", "reload"]


async def test_reindex_prunes_deleted_entry_and_adds_upload(client, qs, paths, built_bank):
    key = f"data/{built_bank}/{DOCS[1]['file']}"
    await client.delete(f"/admin/entries?index_name={built_bank}&key={key}")
    await client.post(f"/admin/entries?index_name={built_bank}", form={"tittel": "Ny"},
                      files={"file": FileStorage(io.BytesIO(make_pdf(["Helt ny tekst om fotball"])),
                                                 filename="fotball.pdf")})
    pending = await (await client.get(f"/admin/reindex/pending?index_name={built_bank}")).get_json()
    assert pending["to_prune"] == 1
    assert pending["to_ingest"] == [str(paths.data_dir / built_bank / "fotball.pdf")]

    job = await poll_build(client, await start(client, built_bank))
    assert job["status"] == "done", job
    assert event_names(job)[0] == "pruned"
    files = {n.metadata.get("filename") for n in current_state().indexes.indexes[built_bank]["index"].docstore.docs.values()}
    assert files == {DOCS[0]["file"], "fotball.pdf"}


async def test_reindex_full_clears_first(client, paths, built_bank):
    job = await poll_build(client, await start(client, built_bank, 'full'))
    assert job["status"] == "done"
    names = event_names(job)
    assert names[0] == "cleared"
    assert names.count("doc_done") == 2


async def test_reindex_missing_file_is_error_event(client, paths, seeded_bank):
    (paths.data_dir / seeded_bank / DOCS[0]["file"]).unlink()
    job = await poll_build(client, await start(client, seeded_bank))
    assert job["status"] == "error"
    assert event_names(job) == ["error"]
    message = job["events"][0]["message"]
    assert message == f"1 fil(er) i dokumentlisten finnes ikke på disk: {DOCS[0]['file']}"
    assert str(paths.data_dir) not in message


async def test_reindex_empty_bank_reports_no_index(client, paths):
    paths.document_store.write_text(json.dumps({"tom": []}))
    job = await poll_build(client, await start(client, 'tom'))
    # run_incremental_ingest emits "done" first, then the server notices no index.
    assert event_names(job) == ["start", "done", "error"]
    assert job["status"] == "error"
    assert job["events"][-1]["message"].startswith("Ingen dokumenter ble indeksert for 'tom'")


async def test_reindex_validation(client):
    assert (await client.post("/admin/reindex?index_name=bad name")).status_code == 400
    resp = await client.post("/admin/reindex?index_name=ok&mode=everything")
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Invalid mode: 'everything' (expected 'incremental' or 'full')"}
    resp = await client.get("/admin/reindex/finnes-ikke")
    assert resp.status_code == 404
    assert await resp.get_json() == {"error": "Job not found"}


async def test_reindex_poll_bad_last_is_400(client, qs):
    current_state().jobs.builds["j"] = {"status": "running", "events": [], "index_name": "x"}
    assert (await client.get("/admin/reindex/j?last=abc")).status_code == 400


async def test_pending_validation(client):
    assert (await client.get("/admin/reindex/pending?index_name=")).status_code == 400
    body = await (await client.get("/admin/reindex/pending?index_name=ukjent")).get_json()
    assert body == {"ok": True, "total": 0, "to_ingest": [], "to_prune": 0}


async def test_backfill_manifest(client, paths, built_bank):
    manifest = paths.index_storage / built_bank / "_ingested_docs.json"
    manifest.write_text("[]")
    resp = await client.post(f"/admin/reindex/backfill-manifest?index_name={built_bank}")
    body = await resp.get_json()
    assert resp.status_code == 200
    assert body == {"ok": True, "index_name": built_bank, "in_index": 2, "entries": 2,
                    "recorded": 2, "added": 2, "still_unbuilt": []}
    assert len(json.loads(manifest.read_text())) == 2


async def test_backfill_manifest_errors(client, seeded_bank):
    resp = await client.post(f"/admin/reindex/backfill-manifest?index_name={seeded_bank}")
    assert resp.status_code == 404  # not built
    assert (await client.post("/admin/reindex/backfill-manifest?index_name=")).status_code == 400


async def test_reindex_status_done_only_after_reload(client, qs, seeded_bank, monkeypatch):
    import threading
    release = threading.Event()
    real_load = index_registry.load_index_from_storage

    def slow_load(ctx):
        release.wait(timeout=10)
        return real_load(ctx)
    monkeypatch.setattr(index_registry, "load_index_from_storage", slow_load)

    job_id = await start(client, seeded_bank)
    try:
        for _ in range(500):
            job = await (await client.get(f"/admin/reindex/{job_id}?last=0")).get_json()
            if any(e["event"] == "done" for e in job["events"]):
                break
            await asyncio.sleep(0.02)
        assert job["status"] == "running"
    finally:
        release.set()
        await poll_build(client, job_id)


async def test_second_build_of_same_bank_is_rejected(client, qs, paths, seeded_bank, monkeypatch):
    """Audit H4: two builds of one bank corrupt the index/manifest pairing."""
    import threading
    release = threading.Event()
    real_load = index_registry.load_index_from_storage
    monkeypatch.setattr(index_registry, "load_index_from_storage", lambda ctx: (release.wait(10), real_load(ctx))[1])

    paths.document_store.write_text(json.dumps({**json.loads(paths.document_store.read_text()),
                                                "annen": []}))
    job_id = await start(client, seeded_bank)
    try:
        resp = await client.post(f"/admin/reindex?index_name={seeded_bank}&mode=full")
        assert resp.status_code == 409
        body = await resp.get_json()
        assert body["code"] == "build_running" and body["job_id"] == job_id
        assert body["job_kind"] == "build"
        # Another bank is not blocked.
        other = await start(client, "annen")
        assert (await poll_build(client, other))["status"] == "error"  # empty bank
    finally:
        release.set()
    assert (await poll_build(client, job_id))["status"] == "done"
    # Free again once the first build has finished.
    job = await poll_build(client, await start(client, seeded_bank))
    assert job["status"] == "done"


async def test_failed_build_releases_the_bank(client, paths, seeded_bank):
    (paths.data_dir / seeded_bank / DOCS[0]["file"]).unlink()
    assert (await poll_build(client, await start(client, seeded_bank)))["status"] == "error"
    assert (await poll_build(client, await start(client, seeded_bank)))["status"] == "error"


async def test_concurrent_builds_are_capped(client, qs, paths, seeded_bank, monkeypatch):
    import threading
    monkeypatch.setattr(config, "MAX_CONCURRENT_BUILDS", 1)
    release = threading.Event()
    real_load = index_registry.load_index_from_storage
    monkeypatch.setattr(index_registry, "load_index_from_storage", lambda ctx: (release.wait(10), real_load(ctx))[1])
    paths.document_store.write_text(json.dumps({**json.loads(paths.document_store.read_text()),
                                                "annen": []}))
    job_id = await start(client, seeded_bank)
    try:
        resp = await client.post("/admin/reindex?index_name=annen")
        assert resp.status_code == 429
        assert (await resp.get_json())["code"] == "too_many_jobs"
    finally:
        release.set()
    assert (await poll_build(client, job_id))["status"] == "done"
    assert (await poll_build(client, await start(client, "annen")))["status"] == "error"  # empty bank


def _block_reload(qs, monkeypatch):
    import threading
    release = threading.Event()
    real_load = index_registry.load_index_from_storage
    monkeypatch.setattr(index_registry, "load_index_from_storage", lambda ctx: (release.wait(10), real_load(ctx))[1])
    return release


async def test_delete_during_build_is_409_and_bank_is_not_resurrected(client, qs, paths, seeded_bank, monkeypatch):
    release = _block_reload(qs, monkeypatch)
    job_id = await start(client, seeded_bank)
    try:
        resp = await client.delete(f"/admin/indexes?index_name={seeded_bank}&confirm={seeded_bank}")
        assert resp.status_code == 409
        body = await resp.get_json()
        assert body["code"] == "build_running" and body["job_kind"] == "build" and body["job_id"] == job_id
    finally:
        release.set()
    assert (await poll_build(client, job_id))["status"] == "done"
    resp = await client.delete(f"/admin/indexes?index_name={seeded_bank}&confirm={seeded_bank}")
    assert resp.status_code == 200
    assert seeded_bank not in current_state().indexes.indexes


async def test_build_does_not_reload_a_bank_removed_from_the_store(client, qs, paths, seeded_bank, monkeypatch):
    import utils.create_lab_vectorindex.ingest_pdfs as ingest_pdfs
    real = ingest_pdfs.run_incremental_ingest

    def ingest_then_drop(**kw):
        real(**kw)
        paths.document_store.write_text("{}")  # bank removed while the build ran
    monkeypatch.setattr(ingest_pdfs, "run_incremental_ingest", ingest_then_drop)
    job = await poll_build(client, await start(client, seeded_bank))
    assert job["status"] == "error"
    assert seeded_bank not in current_state().indexes.indexes
    assert "reload" not in event_names(job)


async def test_build_running_names_a_delete_in_progress(client, qs, seeded_bank):
    current_state().jobs.active_builds[seeded_bank] = DELETING
    resp = await client.post(f"/admin/reindex?index_name={seeded_bank}")
    assert resp.status_code == 409
    body = await resp.get_json()
    assert body["code"] == "build_running" and body["job_kind"] == "delete" and body["job_id"] is None


async def test_build_finishes_on_the_state_it_started_on(client, qs, seeded_bank, monkeypatch):
    """A job keeps the AppState its handler started it on: installing another
    one meanwhile (a second create_app()) must not break it or leak its slot."""
    import threading
    from server import state
    from server.state import AppState
    release = threading.Event()
    real_load = index_registry.load_index_from_storage

    def slow_load(ctx):
        release.wait(timeout=10)
        return real_load(ctx)
    monkeypatch.setattr(index_registry, "load_index_from_storage", slow_load)

    started_on = current_state()
    job_id = await start(client, seeded_bank)
    other = state.install(AppState(llm=started_on.llm))
    try:
        release.set()
        for _ in range(500):
            if started_on.jobs.builds[job_id]["status"] != "running":
                break
            await asyncio.sleep(0.02)
    finally:
        release.set()
        state.install(started_on)
        other.jobs.shutdown()
    job = started_on.jobs.builds[job_id]
    assert job["status"] == "done", job["events"]
    assert started_on.jobs.active_builds == {}
    assert seeded_bank in started_on.indexes.indexes
    assert other.jobs.builds == {} and other.indexes.indexes == {}
