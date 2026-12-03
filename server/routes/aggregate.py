"""Analyses (aggregate): start a job, poll it, cancel it, download the report."""
import asyncio
import json
import logging
import threading
import time
import uuid
from urllib.parse import quote

from quart import Blueprint, jsonify, request

import aggregate_workflow
from aggregate_workflow import aggregate_graph
from server import config, state
from server.analysis.query_types import effective_cfg
from server.analysis.report import REPORT_FORMATS, render_report
from server.errors import too_busy
from server.retrieval.citations import citation_link, looks_like_web_url
from server.validation import MAX_CHUNKS_PER_DOC, MAX_N_PERSONAS, last_param, num_param, text_fingerprint

bp = Blueprint("aggregate", __name__)


def _parse_aggregate_body(body):
    if not isinstance(body, dict):
        body = {}
    question = body.get("question")
    return {
        "question":      question.strip() if isinstance(question, str) else "",
        "query_type":    body.get("query_type", "problems"),
        "n_personas":    num_param(body.get("n_personas"), "n_personas", 3, 1, MAX_N_PERSONAS),
        "chunks_per_doc":num_param(body.get("chunks_per_doc"), "chunks_per_doc", 4, 1, MAX_CHUNKS_PER_DOC),
        "filters":       body.get("filters") or {},
        "index_name":    body.get("index_name", ""),
        # Cross-document syntese is opt-in; per-document analysis is always returned.
        "include_aggregate": bool(body.get("include_aggregate", True)),
        # Output language for both extraction and syntese; unknown codes fall
        # back to Norwegian inside _language_directive.
        "language":      body.get("language") or "no",
    }


@bp.post("/aggregate/stream")
async def aggregate_stream():
    """
    Start an aggregate job and return a job_id.
    The client then polls GET /aggregate/stream/<job_id> for progress events.
    """
    raw = await request.get_data(as_text=True)
    try:
        body = json.loads(raw) if raw else {}
    except Exception as e:
        logging.info("[/aggregate/stream] JSON parse error (%d bytes): %s", len(raw), e)
        body = {}
    if isinstance(body, dict):
        logging.info("[/aggregate/stream] query_type=%r question %s", body.get("query_type"),
                     text_fingerprint(body.get("question")))
    try:
        params = _parse_aggregate_body(body)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    index_name, entry, err = state.current().indexes.index_or_error(params.get("index_name"))
    if err:
        return err

    print(f"[/aggregate/stream] index={index_name} filters={params.get('filters')}", flush=True)
    # An empty question is allowed: the analysis is then driven by the query type's
    # system prompt (see _resolve_question in aggregate_workflow).

    jobs = state.current().jobs
    jobs.purge_old_analyses()  # drop results that have outlived their TTL
    if jobs.running_analyses() >= config.MAX_CONCURRENT_ANALYSES:
        return too_busy("analyser")
    job_id = str(uuid.uuid4())
    cancel_event = threading.Event()
    jobs.analyses[job_id] = {"status": "running", "events": [], "result": None, "cancel_event": cancel_event}

    loop = asyncio.get_event_loop()
    models = state.current().llm

    def _emit_job(item):
        if item is None:
            return
        jobs.analyses[job_id]["events"].append(item)
        if item.get("event") == "result":
            jobs.analyses[job_id]["status"] = "done"
            jobs.analyses[job_id]["result"] = item
            jobs.analyses[job_id]["done_at"] = time.monotonic()
        elif item.get("event") == "error":
            jobs.analyses[job_id]["status"] = "error"
            jobs.analyses[job_id]["done_at"] = time.monotonic()
        elif item.get("event") == "cancelled":
            jobs.analyses[job_id]["status"] = "cancelled"
            jobs.analyses[job_id]["done_at"] = time.monotonic()

    class QueueProxy:
        def put_nowait(self, item): loop.call_soon_threadsafe(_emit_job, item)
        def put(self, item):        loop.call_soon_threadsafe(_emit_job, item)

    def _run():
        try:
            graph_state = {**params,
                "document_store_path": entry["doc_store_path"],
                "index_name": index_name,
                "index": entry["index"], "llm": models.extract,
                "extract_llm": models.extract, "aggregate_llm": models.aggregate,
                # Effective (possibly user-edited) prompts for this query type.
                "query_type_cfg": effective_cfg(params["query_type"]),
                "documents": [], "per_doc_findings": [], "result": None,
                "event_queue": QueueProxy(),
                "cancel_event": cancel_event,
            }
            final = aggregate_graph.invoke(graph_state)
            if cancel_event.is_set():
                loop.call_soon_threadsafe(_emit_job, {"event": "cancelled", "message": "Avbrutt av bruker"})
                return
            per_doc = [
                {
                    "tittel":            f.tittel,
                    "filename":          f.filename,
                    "kilde_url":         f.kilde_url,
                    "doc_link":          f.doc_link,
                    "publisert_av":      f.publisert_av,
                    "publisert_arstall": f.publisert_arstall,
                    "findings":          f.findings,
                    "structured":        f.structured,
                    "chunks":            [
                        {
                            "page":      c.page,
                            "excerpt":   c.excerpt,
                            # Deep link to the original source (URL entry or materialized file).
                            "deep_link": citation_link(
                                f.filename if looks_like_web_url(f.filename) else None,
                                f.kilde_url, f.kilde_type, c.page, c.excerpt),
                        }
                        for c in f.chunks
                    ],
                }
                for f in (final.get("per_doc_findings") or [])
                if f.findings or f.structured
            ]
            loop.call_soon_threadsafe(_emit_job, {
                "event":            "result",
                **(final["result"] or {}),
                "index_name":       index_name,
                "per_doc_findings": per_doc,
            })
        except Exception as e:
            logging.error("[/aggregate/stream] failed: %s", e, exc_info=True)
            message = (str(e) if isinstance(e, aggregate_workflow.BankNotFoundError)
                       else "Analysen feilet. Prøv igjen, eller kontakt administrator.")
            loop.call_soon_threadsafe(_emit_job, {"event": "error", "message": message})
        finally:
            # Runs on the loop after any terminal event this thread queued. If
            # there was none (a BaseException escaped), end the job so it
            # doesn't hold an analysis slot until the TTL purge.
            loop.call_soon_threadsafe(_ensure_terminal)

    def _ensure_terminal():
        if jobs.analyses.get(job_id, {}).get("status") == "running":
            _emit_job({"event": "error", "message": "Analysen feilet. Prøv igjen, eller kontakt administrator."})

    loop.run_in_executor(jobs.analysis_executor, _run)

    return jsonify({"job_id": job_id})


@bp.post("/aggregate/cancel/<job_id>")
async def aggregate_cancel(job_id):
    """Request cancellation of a running aggregate job."""
    job = state.current().jobs.analyses.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    if job["status"] != "running":
        return jsonify({"ok": True, "status": job["status"], "message": "Already finished"})
    cancel_event = job.get("cancel_event")
    if cancel_event is not None:
        cancel_event.set()
    return jsonify({"ok": True, "status": "cancelling"})


@bp.get("/aggregate/stream/<job_id>")
async def aggregate_stream_poll(job_id):
    """
    Poll for job progress. Returns all events since last_index.
    GET /aggregate/stream/<job_id>?last=0
    """
    job = state.current().jobs.analyses.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    try:
        last = last_param()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    new_events = job["events"][last:]
    status = job["status"]
    total  = len(job["events"])

    # Finished jobs of every kind stay readable (a second tab may poll the
    # same job) until _purge_old_jobs drops them after JOB_TTL_SECONDS.

    return jsonify({
        "status": status,
        "events": new_events,
        "total":  total,
    })


@bp.get("/aggregate/report/<job_id>")
async def aggregate_report(job_id):
    # ?format=docx (default) or pdf — same content, two renderers. The job is kept
    # so both variants can be downloaded from the one finished analysis.
    fmt = (request.args.get("format") or "docx").lower()
    if fmt not in REPORT_FORMATS:
        return jsonify({"error": f"Unknown format '{fmt}' — use docx or pdf"}), 400
    mimetype = REPORT_FORMATS[fmt]

    job = state.current().jobs.analyses.get(job_id)
    if not job:
        return jsonify({"error": "Job not found — may have expired"}), 404
    if job["status"] != "done":
        return jsonify({"error": "Job not finished yet"}), 400

    result = job.get("result") or {}
    loop = asyncio.get_event_loop()
    try:
        data = await loop.run_in_executor(None, _generate_report, result, fmt)
    except Exception as e:
        logging.error("Report generation (%s) failed: %s", fmt, e, exc_info=True)
        return jsonify({"error": "Report generation failed"}), 500

    from quart import Response
    question_slug = "".join(c if c.isalnum() else "_" for c in result.get("question", "rapport")[:40])
    # RFC 5987: filename* carries percent-encoded UTF-8. Raw «ø» in the header
    # reaches a browser as Latin-1 mojibake ("mÃ¸ter").
    filename = quote(f"{question_slug}.{fmt}")
    return Response(
        data,
        mimetype=mimetype,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"},
    )


def _generate_report(result: dict, fmt: str) -> bytes:
    return render_report(result, effective_cfg(result.get("query_type", "")) or {}, fmt)
