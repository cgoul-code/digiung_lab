"""Characterization: /aggregate/* job lifecycle with the fake chat model."""
import asyncio
import json
import threading

import pytest

import aggregate_workflow
from tests.conftest import BANK, DOCS, default_chat_response, poll_job, write_store
from server import config
from server.state import current as current_state

BODY = {"question": "Hva handler dokumentene om?", "query_type": "free", "index_name": BANK,
        "filters": {}, "include_aggregate": True, "language": "no"}


async def start(client, body) -> str:
    resp = await client.post("/aggregate/stream", data=json.dumps(body))
    assert resp.status_code == 200, await resp.get_data(as_text=True)
    body = await resp.get_json()
    assert set(body) == {"job_id"}
    return body["job_id"]


async def test_aggregate_while_loading_is_503(client):
    resp = await client.post("/aggregate/stream", data=json.dumps(BODY))
    assert resp.status_code == 503
    assert (await resp.get_json())["error"] == "server_not_ready"


async def test_aggregate_job_lifecycle_and_report(client, qs, built_bank, fake_llm):
    job_id = await start(client, BODY)
    job = await poll_job(client, f"/aggregate/stream/{job_id}?last=0")
    assert job["status"] == "done", job
    assert set(job) == {"status", "events", "total"}
    names = [e["event"] for e in job["events"]]
    assert names[0] == "node" and names[-1] == "result"
    assert names.count("doc_start") == 2 and names.count("doc_done") == 2

    result = job["events"][-1]
    assert result["question"] == BODY["question"]
    assert result["query_type"] == "free"
    assert result["index_name"] == built_bank
    assert result["aggregated"] is True
    assert result["documents_visited"] == 2 and result["documents_with_findings"] == 2
    (item,) = result["findings"]
    assert item["label"] == "Felles tema"
    assert item["sources"] == [{"tittel": DOCS[0]["tittel"], "pages": [1], "kilde_url": "",
                                "doc_link": item["sources"][0]["doc_link"]}]
    assert item["sources"][0]["doc_link"].startswith(f"/document/file?index_name={built_bank}")

    per_doc = result["per_doc_findings"]
    assert [d["tittel"] for d in per_doc] == [d["tittel"] for d in DOCS]
    assert per_doc[0]["findings"] == ["Testfunn fra dokumentet", "Enda et funn"]
    assert set(per_doc[0]) == {"tittel", "filename", "kilde_url", "doc_link", "publisert_av",
                               "publisert_arstall", "findings", "structured", "chunks"}
    assert set(per_doc[0]["chunks"][0]) == {"page", "excerpt", "deep_link"}
    assert len(fake_llm.calls) == 3  # two extractions + one aggregation

    # Polling a done job again keeps it (for the report download).
    again = await (await client.get(f"/aggregate/stream/{job_id}?last={job['total']}")).get_json()
    assert again == {"status": "done", "events": [], "total": job["total"]}

    for fmt, mime, magic in (("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", b"PK"),
                             ("pdf", "application/pdf", b"%PDF")):
        resp = await client.get(f"/aggregate/report/{job_id}?format={fmt}")
        assert resp.status_code == 200, fmt
        assert resp.mimetype == mime
        assert (await resp.get_data()).startswith(magic)
        assert resp.headers["Content-Disposition"] == (
            f"attachment; filename*=UTF-8''Hva_handler_dokumentene_om_.{fmt}")
    # Default format is docx.
    assert (await client.get(f"/aggregate/report/{job_id}")).mimetype.endswith("document")


async def test_aggregate_without_synthesis_skips_aggregate_llm(client, built_bank, fake_llm):
    job_id = await start(client, {**BODY, "include_aggregate": False, "question": ""})
    job = await poll_job(client, f"/aggregate/stream/{job_id}?last=0")
    result = job["events"][-1]
    assert result["aggregated"] is False and result["findings"] == []
    # Empty question → the query type's default_question.
    assert result["question"] == aggregate_workflow.QUERY_TYPES["free"]["default_question"]
    assert len(result["per_doc_findings"]) == 2
    assert len(fake_llm.calls) == 2


async def test_aggregate_filters_documents(client, built_bank):
    job_id = await start(client, {**BODY, "filters": {"publisert_av": "nifu"}})
    job = await poll_job(client, f"/aggregate/stream/{job_id}?last=0")
    assert job["events"][0]["total_docs"] == 1
    assert [d["filename"] for d in job["events"][-1]["per_doc_findings"]] == [DOCS[1]["file"]]


async def test_aggregate_bad_json_body_is_treated_as_empty(client, built_bank):
    # Unparseable body → {} → defaults (query_type "problems", no index_name →
    # the first loaded bank).
    resp = await client.post("/aggregate/stream", data="{not json")
    job = await poll_job(client, f"/aggregate/stream/{(await resp.get_json())['job_id']}?last=0")
    assert job["events"][-1]["query_type"] == "problems"
    assert job["events"][-1]["index_name"] == built_bank


async def test_aggregate_error_event(client, qs, built_bank, monkeypatch):
    def broken(state):
        raise RuntimeError("graph exploded")
    monkeypatch.setattr(aggregate_workflow.aggregate_graph, "invoke", broken)
    job_id = await start(client, BODY)
    job = await poll_job(client, f"/aggregate/stream/{job_id}?last=0")
    # The client gets a generic message; the exception text stays in the log.
    assert job == {"status": "error", "total": 1, "events": [
        {"event": "error", "message": "Analysen feilet. Prøv igjen, eller kontakt administrator."}]}
    # An error job stays readable after a full read (until the TTL purge).
    resp = await client.get(f"/aggregate/stream/{job_id}?last=1")
    assert await resp.get_json() == {"status": "error", "events": [], "total": 1}
    assert (await client.get(f"/aggregate/stream/{job_id}?last=0")).status_code == 200


async def test_aggregate_cancel(client, qs, built_bank, fake_llm):
    release = threading.Event()

    def slow(messages):
        release.wait(timeout=10)
        return default_chat_response(messages)
    fake_llm.responder = slow

    job_id = await start(client, BODY)
    for _ in range(200):
        body = await (await client.get(f"/aggregate/stream/{job_id}?last=0")).get_json()
        if any(e["event"] == "doc_start" for e in body["events"]):
            break
        await asyncio.sleep(0.02)
    resp = await client.post(f"/aggregate/cancel/{job_id}")
    assert await resp.get_json() == {"ok": True, "status": "cancelling"}
    release.set()

    for _ in range(500):
        if current_state().jobs.analyses[job_id]["status"] != "running":
            break
        await asyncio.sleep(0.02)
    body = await (await client.get(f"/aggregate/stream/{job_id}?last=0")).get_json()
    assert body["status"] == "cancelled"
    assert body["events"][-1] == {"event": "cancelled", "message": "Avbrutt av bruker"}


async def test_aggregate_cancel_finished_and_unknown(client, qs):
    current_state().jobs.analyses["ferdig"] = {"status": "done", "events": [], "result": {}}
    resp = await client.post("/aggregate/cancel/ferdig")
    assert await resp.get_json() == {"ok": True, "status": "done", "message": "Already finished"}
    assert (await client.post("/aggregate/cancel/ukjent")).status_code == 404


async def test_report_errors(client, qs):
    assert (await client.get("/aggregate/report/x?format=odt")).status_code == 400
    assert (await client.get("/aggregate/report/ukjent")).status_code == 404
    current_state().jobs.analyses["pågår"] = {"status": "running", "events": [], "result": None}
    resp = await client.get("/aggregate/report/pågår")
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Job not finished yet"}
    assert (await client.get("/aggregate/stream/ukjent")).status_code == 404


async def test_finished_jobs_expire_after_ttl(client, qs, built_bank, monkeypatch):
    monkeypatch.setattr(config, "JOB_TTL_SECONDS", -1)
    current_state().jobs.analyses["gammel"] = {"status": "done", "events": [], "result": {}, "done_at": 0.0}
    current_state().jobs.analyses["kjører"] = {"status": "running", "events": [], "result": None}
    job_id = await start(client, BODY)  # purge runs when a job is created
    assert "gammel" not in current_state().jobs.analyses and "kjører" in current_state().jobs.analyses
    await poll_job(client, f"/aggregate/stream/{job_id}?last=0")


# ── Validation (audit C3, M6, M3, L2) ────────────────────────────────────────

async def test_aggregate_poll_bad_last_is_400(client, qs):
    current_state().jobs.analyses["j"] = {"status": "running", "events": [], "result": None}
    assert (await client.get("/aggregate/stream/j?last=abc")).status_code == 400
    assert (await client.get("/aggregate/stream/j?last=-1")).status_code == 400
    assert (await client.get("/aggregate/stream/j?last=0")).status_code == 200


@pytest.mark.parametrize("field,value", [
    ("n_personas", "mange"), ("n_personas", 0), ("n_personas", 10_000), ("n_personas", True),
    ("chunks_per_doc", "x"), ("chunks_per_doc", -1), ("chunks_per_doc", 1_000), ("chunks_per_doc", [4]),
])
async def test_aggregate_bad_numbers_are_400(client, qs, built_bank, field, value):
    resp = await client.post("/aggregate/stream", json={**BODY, field: value})
    assert resp.status_code == 400
    assert field in (await resp.get_json())["error"]
    assert current_state().jobs.analyses == {}


def test_workflow_never_reads_another_banks_documents(paths):
    write_store(paths, {"a": [{"filnavn": "a.pdf"}], "b": [{"filnavn": "b.pdf"}]})
    with pytest.raises(aggregate_workflow.BankNotFoundError):
        aggregate_workflow._read_doc_store_entries(str(paths.document_store), "slettet")
    assert aggregate_workflow._read_doc_store_entries(str(paths.document_store), "a") == [{"filnavn": "a.pdf"}]


async def test_aggregate_on_bank_deleted_from_store_is_error(client, qs, paths, built_bank, fake_llm):
    write_store(paths, {"annen": [{"tittel": "Annen", "filnavn": "data/annen/x.pdf"}]})
    job = await poll_job(client, f"/aggregate/stream/{await start(client, BODY)}?last=0")
    assert job["status"] == "error"
    assert fake_llm.calls == []


async def test_error_job_can_be_polled_twice(client, qs):
    current_state().jobs.analyses["feil"] = {"status": "error", "events": [{"event": "error", "message": "x"}], "result": None}
    await client.get("/aggregate/stream/feil?last=1")  # tab 1 has seen everything
    assert (await client.get("/aggregate/stream/feil?last=1")).status_code == 200  # tab 2


# ── Damage limits (audit C3) ─────────────────────────────────────────────────

async def test_concurrent_analyses_are_capped(client, qs, built_bank, monkeypatch):
    monkeypatch.setattr(config, "MAX_CONCURRENT_ANALYSES", 1)
    release = threading.Event()
    threads = []
    real_invoke = aggregate_workflow.aggregate_graph.invoke

    def slow_invoke(state):
        threads.append(threading.current_thread().name)
        release.wait(timeout=10)
        return real_invoke(state)
    monkeypatch.setattr(aggregate_workflow.aggregate_graph, "invoke", slow_invoke)

    job_id = await start(client, BODY)
    try:
        resp = await client.post("/aggregate/stream", data=json.dumps(BODY))
        assert resp.status_code == 429
        body = await resp.get_json()
        assert body["code"] == "too_many_jobs" and "analyser" in body["error"]
    finally:
        release.set()
    assert (await poll_job(client, f"/aggregate/stream/{job_id}?last=0"))["status"] == "done"
    # The analysis ran on the dedicated executor, not the shared default one.
    assert threads and threads[0].startswith("analysis")
    await poll_job(client, f"/aggregate/stream/{await start(client, BODY)}?last=0")


async def test_aggregate_does_not_log_the_question(client, built_bank, caplog, capsys):
    import logging
    caplog.set_level(logging.INFO)
    secret = "Hvordan har Kari Nordmann det etter operasjonen?"
    await poll_job(client, f"/aggregate/stream/{await start(client, {**BODY, 'question': secret})}?last=0")
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().out


async def test_analysis_slot_is_released_after_a_base_exception(client, qs, built_bank, monkeypatch):
    """Review #7: a BaseException (not Exception) in the worker left the job
    "running", holding a slot until the TTL purge."""
    class Boom(BaseException):
        pass

    def explode(state):
        raise Boom()
    real_invoke = aggregate_workflow.aggregate_graph.invoke
    monkeypatch.setattr(aggregate_workflow.aggregate_graph, "invoke", explode)
    monkeypatch.setattr(config, "MAX_CONCURRENT_ANALYSES", 1)
    job = await poll_job(client, f"/aggregate/stream/{await start(client, BODY)}?last=0", timeout=5)
    assert job["status"] == "error"
    monkeypatch.setattr(aggregate_workflow.aggregate_graph, "invoke", real_invoke)
    await poll_job(client, f"/aggregate/stream/{await start(client, BODY)}?last=0")


async def test_report_filename_is_percent_encoded(client, built_bank, fake_llm):
    # filename*=UTF-8'' takes percent-encoded bytes (RFC 5987); the client
    # decodes it with decodeURIComponent. Sent raw, «ø» arrived as «Ã¸».
    job_id = await start(client, {**BODY, "question": "Hva møter ungdom?"})
    job = await poll_job(client, f"/aggregate/stream/{job_id}?last=0")
    assert job["status"] == "done", job
    resp = await client.get(f"/aggregate/report/{job_id}?format=pdf")
    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"] == (
        "attachment; filename*=UTF-8''Hva_m%C3%B8ter_ungdom_.pdf")
