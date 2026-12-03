"""Characterization: bank lifecycle and per-bank settings under /admin."""
import json

import pytest

from tests.conftest import BANK, DOCS, read_store, write_store
from server import config
from server.jobs import build
from server.state import current as current_state


# ── POST /admin/indexes ───────────────────────────────────────────────────────

async def test_create_bank_by_query_param(client, paths):
    resp = await client.post("/admin/indexes?name=ny_bank")
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": True, "name": "ny_bank", "count": 0,
                                     "query_types": [], "materialize_job_id": None}
    assert read_store(paths) == {"ny_bank": []}


async def test_create_bank_by_body_with_seed_and_query_types(client, paths, seeded_bank):
    seed = read_store(paths)[seeded_bank]
    resp = await client.post("/admin/indexes", json={
        "name": "kopi", "entries": seed + [seed[0], "junk", {"tittel": "uten nøkkel"}],
        "query_types": ["free", "ukjent", "problems"],
    })
    body = await resp.get_json()
    assert resp.status_code == 200
    assert body["count"] == 2  # duplicates, non-dicts and key-less entries dropped
    # Cleaned to catalogue order, unknown keys dropped.
    assert body["query_types"] == ["problems", "free"]
    assert body["materialize_job_id"] is None  # no URL entries → no job
    assert read_store(paths)["kopi"] == seed
    qt = json.loads((paths.settings_dir / "index_query_types.json").read_text())
    assert qt == {"kopi": ["problems", "free"]}


@pytest.mark.parametrize("name", ["", "has space", "../x", "æøå"])
async def test_create_bank_invalid_name(client, name):
    resp = await client.post("/admin/indexes", json={"name": name})
    assert resp.status_code == 400
    assert (await resp.get_json())["error"].startswith("Invalid index_name")


async def test_create_bank_duplicate_is_409(client, seeded_bank):
    resp = await client.post(f"/admin/indexes?name={seeded_bank}")
    assert resp.status_code == 409
    assert await resp.get_json() == {"error": f"Index '{seeded_bank}' already exists"}


async def test_create_bank_with_url_entries_starts_materialize_job(client, qs, monkeypatch):
    calls = []

    def fake_materialize_job(st, job_id, name, loop):
        assert st is current_state()
        calls.append((job_id, name))
        loop.call_soon_threadsafe(st.jobs.builds[job_id].update, {"status": "done"})

    monkeypatch.setattr(build, "run_materialize_job", fake_materialize_job)
    resp = await client.post("/admin/indexes", json={
        "name": "nett", "entries": [{"url": "https://example.org/a.pdf", "tittel": "A"}]})
    body = await resp.get_json()
    job_id = body["materialize_job_id"]
    assert job_id
    from tests.conftest import poll_job
    done = await poll_job(client, f"/admin/reindex/{job_id}?last=0")
    assert done == {"status": "done", "index_name": "nett", "events": [], "total": 0}
    assert calls == [(job_id, "nett")]


# ── DELETE /admin/indexes ─────────────────────────────────────────────────────

async def test_delete_bank_requires_matching_confirm(client, seeded_bank):
    resp = await client.delete(f"/admin/indexes?index_name={seeded_bank}")
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Pass confirm=<index_name> matching index_name"}


async def test_delete_unknown_bank_is_404(client, paths):
    write_store(paths, {})
    resp = await client.delete("/admin/indexes?index_name=x&confirm=x")
    assert resp.status_code == 404


async def test_delete_bank_cascades(client, qs, paths, built_bank):
    s = paths.settings_dir
    (s / "index_query_types.json").write_text(json.dumps({built_bank: ["free"], "other": ["free"]}))
    (s / "bank_labels.json").write_text(json.dumps({built_bank: "Visningsnavn"}))
    (s / "skills.json").write_text(json.dumps({"k": {"label": "K", "prompt": "p", "banks": [built_bank, "other"]}}))

    resp = await client.delete(f"/admin/indexes?index_name={built_bank}&confirm={built_bank}")
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": True, "name": built_bank, "removed": {
        "entries": len(DOCS), "index_dir": True, "data_dir": True, "blobs": 0, "kept_files": 0}}

    assert built_bank not in read_store(paths)
    assert not (paths.index_storage / built_bank).exists()
    assert not (paths.data_dir / built_bank).exists()
    assert json.loads((s / "index_query_types.json").read_text()) == {"other": ["free"]}
    assert json.loads((s / "bank_labels.json").read_text()) == {}
    assert json.loads((s / "skills.json").read_text())["k"]["banks"] == ["other"]
    health = await (await client.get("/health")).get_json()
    assert health["indexes_loaded"] == []
    assert health["expected"] == []
    assert health["status"] == "error"  # nothing expected any more


# ── Known bugs (audit), expressed as the desired behaviour ────────────────────

@pytest.mark.xfail(strict=True, reason="audit C1, deferred by owner decision: no authentication on /admin/* — "
                          "anyone can delete a bank")
async def test_admin_delete_requires_authentication(client, seeded_bank):
    resp = await client.delete(f"/admin/indexes?index_name={seeded_bank}&confirm={seeded_bank}")
    assert resp.status_code in (401, 403)


@pytest.mark.xfail(strict=True, reason="audit C1, deferred by owner decision: no authentication on /admin/* — "
                          "anyone can create a bank")
async def test_admin_create_requires_authentication(client, paths):
    write_store(paths, {})
    resp = await client.post("/admin/indexes?name=inntrenger")
    assert resp.status_code in (401, 403)


async def test_bank_name_user_history_is_reserved(client, paths):
    """Audit H2: a bank named `_user_history` shares INDEX_STORAGE with per-user
    history, so deleting it would wipe every user's history."""
    write_store(paths, {})
    h = {"X-MS-CLIENT-PRINCIPAL-NAME": "ola@example.org"}
    await client.put("/history", json=[{"question": "q", "answer": "a"}], headers=h)

    assert (await client.post("/admin/indexes?name=_user_history")).status_code == 400
    # Even if such a key got into the store by hand, the API won't touch it.
    write_store(paths, {"_user_history": []})
    resp = await client.delete("/admin/indexes?index_name=_user_history&confirm=_user_history")
    assert resp.status_code == 400
    assert (await client.post("/admin/reindex?index_name=_user_history&mode=full")).status_code == 400

    body = await (await client.get("/history", headers=h)).get_json()
    assert body["history"] == [{"question": "q", "answer": "a"}]


async def test_delete_bank_keeps_files_other_banks_reference(client, paths, seeded_bank):
    """Audit H5: a seeded copy keeps the source bank's filnavn, so deleting the
    source bank must keep those files and delete only the rest."""
    seed = read_store(paths)[seeded_bank]
    (paths.data_dir / seeded_bank / "bare_her.pdf").write_bytes(b"%PDF-1.4")
    await client.post("/admin/indexes", json={"name": "kopi", "entries": seed[:1]})
    resp = await client.delete(f"/admin/indexes?index_name={seeded_bank}&confirm={seeded_bank}")
    removed = (await resp.get_json())["removed"]
    assert removed["data_dir"] is False and removed["kept_files"] == 1
    resp = await client.get(f"/document/file?index_name=kopi&key={seed[0]['filnavn']}")
    assert resp.status_code == 200
    assert sorted(p.name for p in (paths.data_dir / seeded_bank).iterdir()) == [DOCS[0]["file"]]


async def test_delete_bank_without_shared_files_removes_data_dir(client, paths, seeded_bank):
    resp = await client.delete(f"/admin/indexes?index_name={seeded_bank}&confirm={seeded_bank}")
    removed = (await resp.get_json())["removed"]
    assert removed["data_dir"] is True and removed["kept_files"] == 0
    assert not (paths.data_dir / seeded_bank).exists()


# ── Bank labels ───────────────────────────────────────────────────────────────

async def test_bank_label_set_rename_and_reset(client, paths, seeded_bank):
    resp = await client.put(f"/admin/bank-labels/{seeded_bank}", json={"label": "  Min   bank "})
    assert await resp.get_json() == {"ok": True, "index_name": seeded_bank, "label": "Min bank"}
    assert await (await client.get("/bank-labels")).get_json() == {seeded_bank: "Min bank"}

    # Empty label → back to the key, entry removed.
    resp = await client.put(f"/admin/bank-labels/{seeded_bank}", json={"label": ""})
    assert await resp.get_json() == {"ok": True, "index_name": seeded_bank, "label": seeded_bank}
    assert await (await client.get("/bank-labels")).get_json() == {}


async def test_bank_label_errors(client, paths, seeded_bank):
    write_store(paths, {seeded_bank: [], "annen": []})
    assert (await client.put("/admin/bank-labels/bad name", json={"label": "x"})).status_code == 400
    assert (await client.put("/admin/bank-labels/ukjent", json={"label": "x"})).status_code == 404
    assert (await client.put(f"/admin/bank-labels/{seeded_bank}", json={"label": 5})).status_code == 400
    assert (await client.put(f"/admin/bank-labels/{seeded_bank}", json={"label": "x" * 81})).status_code == 400
    # Clashes with another bank's key (case-insensitive) → 409.
    resp = await client.put(f"/admin/bank-labels/{seeded_bank}", json={"label": "ANNEN"})
    assert resp.status_code == 409


# ── Example questions ─────────────────────────────────────────────────────────

async def test_example_questions_set_and_clear(client, seeded_bank):
    assert await (await client.get("/admin/example-questions")).get_json() == {}
    raw = ["  Hva\n er   dette? ", "Hva er dette?", 5, ""] + [f"q{i}" for i in range(10)]
    resp = await client.put(f"/admin/example-questions/{seeded_bank}", json={"questions": raw})
    body = await resp.get_json()
    assert body["ok"] is True and body["using_defaults"] is False
    assert body["questions"][0] == "Hva er dette?"
    assert len(body["questions"]) == 8  # MAX_EXAMPLES, de-duplicated
    assert (await (await client.get("/admin/example-questions")).get_json())[seeded_bank] == body["questions"]

    resp = await client.put(f"/admin/example-questions/{seeded_bank}", json={"questions": []})
    assert await resp.get_json() == {"ok": True, "index_name": seeded_bank,
                                     "questions": [], "using_defaults": True}
    assert await (await client.get("/admin/example-questions")).get_json() == {}


async def test_example_questions_errors(client, seeded_bank):
    assert (await client.put("/admin/example-questions/ukjent", json={"questions": []})).status_code == 404
    assert (await client.put(f"/admin/example-questions/{seeded_bank}", json={"questions": "x"})).status_code == 400


# ── Per-bank analysetyper ─────────────────────────────────────────────────────

async def test_index_query_types_set_and_clear(client, seeded_bank):
    resp = await client.put(f"/admin/index-query-types/{seeded_bank}",
                            json={"query_types": ["free", "free", "nope", 3, "problems"]})
    assert await resp.get_json() == {"ok": True, "index_name": seeded_bank,
                                     "query_types": ["free", "problems"], "ignored": ["nope"],
                                     "using_defaults": False}
    assert await (await client.get("/admin/index-query-types")).get_json() == {seeded_bank: ["free", "problems"]}

    resp = await client.put(f"/admin/index-query-types/{seeded_bank}", json={"query_types": []})
    assert (await resp.get_json())["using_defaults"] is True
    assert await (await client.get("/admin/index-query-types")).get_json() == {}


async def test_index_query_types_errors(client, seeded_bank):
    assert (await client.put("/admin/index-query-types/ukjent", json={"query_types": []})).status_code == 404
    assert (await client.put(f"/admin/index-query-types/{seeded_bank}", json={})).status_code == 400


# ── Per-bank skills ───────────────────────────────────────────────────────────

async def test_index_skills_toggle(client, paths):
    (paths.settings_dir / "skills.json").write_text(json.dumps({
        "a": {"label": "A", "prompt": "p", "banks": ["x"]},
        "b": {"label": "B", "prompt": "p", "banks": [BANK]},
    }))
    resp = await client.put(f"/admin/index-skills/{BANK}", json={"skills": ["a", "ukjent"]})
    assert await resp.get_json() == {"ok": True, "index_name": BANK, "skills": ["a"]}
    stored = json.loads((paths.settings_dir / "skills.json").read_text())
    assert stored["a"]["banks"] == [BANK, "x"]
    assert stored["b"]["banks"] == []
    # The bank does not have to exist in the document store.
    assert (await client.put("/admin/index-skills/bad name", json={"skills": []})).status_code == 400
    assert (await client.put(f"/admin/index-skills/{BANK}", json={"skills": "a"})).status_code == 400


async def test_materialize_job_is_capped_and_holds_the_bank(client, qs, paths, monkeypatch):
    """Review #3: materialize jobs count as builds and run on the build executor."""
    import threading
    import utils.create_lab_vectorindex.materialize_sources as materialize
    from tests.conftest import poll_job
    from tests.pdf_fixtures import make_pdf
    monkeypatch.setattr(config, "MAX_CONCURRENT_BUILDS", 1)
    write_store(paths, {})
    release, threads = threading.Event(), []

    def slow_fetch(url):
        threads.append(threading.current_thread().name)
        release.wait(10)
        return make_pdf(["PDF"]), "pdf", ""
    monkeypatch.setattr(materialize, "_fetch_as_pdf", slow_fetch)
    seed = [{"url": "https://example.org/a.pdf", "tittel": "A"}]
    job_id = (await (await client.post("/admin/indexes", json={"name": "nett", "entries": seed})).get_json())[
        "materialize_job_id"]
    try:
        resp = await client.post("/admin/indexes", json={"name": "nett2", "entries": seed})
        assert resp.status_code == 429
        assert "nett2" not in read_store(paths)
        for resp in (await client.post("/admin/reindex?index_name=nett"),
                     await client.delete("/admin/indexes?index_name=nett&confirm=nett"),
                     await client.post("/admin/indexes", json={"name": "nett", "entries": seed})):
            assert resp.status_code == 409
            assert await resp.get_json() == {"error": (await resp.get_json())["error"], "code": "build_running",
                                             "job_id": job_id, "job_kind": "materialize"}
    finally:
        release.set()
    assert (await poll_job(client, f"/admin/reindex/{job_id}?last=0"))["status"] == "done"
    assert threads and threads[0].startswith("build")
    assert "nett" not in current_state().jobs.active_builds
    assert read_store(paths)["nett"][0]["kilde_url"] == "https://example.org/a.pdf"


async def test_settings_blob_upload_runs_outside_the_lock(client, qs, paths, seeded_bank, monkeypatch):
    """Review #5: a slow blob upload of skills.json during a bank delete must
    not hold _skills_lock, which GET /admin/skills takes on the event loop."""
    import asyncio
    import json
    import threading
    import time
    import azure_blob
    (paths.settings_dir / "skills.json").write_text(json.dumps(
        {"s": {"label": "S", "description": "", "prompt": "p", "top_k": 5, "dialog": False,
               "banks": [seeded_bank]}}))
    monkeypatch.setattr(azure_blob, "ENABLED", True)
    monkeypatch.setattr(azure_blob, "delete_prefix", lambda *a, **k: 0)
    monkeypatch.setattr(azure_blob, "upload_document_store", lambda *a, **k: True)
    uploading, finished_at = threading.Event(), []

    def slow_upload(path, blob_name):
        uploading.set()
        time.sleep(0.5)
        finished_at.append(time.monotonic())
        return True
    monkeypatch.setattr(azure_blob, "upload_file", slow_upload)

    delete = asyncio.create_task(
        client.delete(f"/admin/indexes?index_name={seeded_bank}&confirm={seeded_bank}"))
    while not uploading.is_set():
        await asyncio.sleep(0.01)
    assert (await client.get("/admin/skills")).status_code == 200
    answered_at = time.monotonic()
    assert (await delete).status_code == 200
    while not finished_at:
        await asyncio.sleep(0.01)
    assert answered_at < finished_at[0], "GET /admin/skills waited for the blob upload"
