"""POST /query: retrieve passages from one bank and let the LLM answer."""
import asyncio
import logging

from llama_index.core.vector_stores import FilterOperator, MetadataFilter
from quart import Blueprint, jsonify, request

from server import config, state
from server.retrieval.citations import citation_link
from server.retrieval.filters import build_filters, combine_and
from server.storage import doc_store
from server.validation import MAX_QUERY_TOP_K, num_param, text_fingerprint

bp = Blueprint("query", __name__)


@bp.post("/query")
async def query():
    """
    POST /query
    Body (JSON):
        {
            "question": "Hva sier rapporten om skolefravær?",
            "top_k":    5,          // optional
            "cutoff":   0.3,        // optional
            "filters":  {           // optional — all combined with AND
                "filename":          "NIFUrapport2023-14.pdf",
                "segment":           "Skolefravær",
                "publisert_av":      "NIFU",
                "publisert_arstall": 2023,
                "type_kilde":        "Rapport",
                "malgruppe":         "Barn og unge"
            }
        }
    """
    body = await request.get_json(force=True)
    body = body if isinstance(body, dict) else {}
    logging.info("[/query] question %s index=%r", text_fingerprint(body.get("question")), body.get("index_name"))

    index_name, entry, err = state.current().indexes.index_or_error(body.get("index_name"))
    if err:
        return err

    question = body.get("question", "").strip()
    if not question:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    try:
        top_k  = num_param(body.get("top_k"), "top_k", config.SIMILARITY_TOP_K, 1, MAX_QUERY_TOP_K)
        cutoff = num_param(body.get("cutoff"), "cutoff", config.SIMILARITY_CUTOFF, 0.0, 1.0, cast=float)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    user_filters = build_filters(body.get("filters") or {})

    # Restrict to filenames currently in document_store.json — keeps /query
    # consistent with /aggregate (which already iterates JSON entries).
    active = doc_store.active_filenames(index_name)
    active_filter = None
    if active is not None:
        if not active:
            return jsonify({
                "question": question,
                "filters":  body.get("filters") or {},
                "answer":   "Ingen aktive dokumenter i indeksen.",
                "sources":  [],
            })
        active_filter = MetadataFilter(key="filename", value=active, operator=FilterOperator.IN)

    filters = combine_and(user_filters, active_filter)
    print(f"[/query] index={index_name} active_count={len(active) if active is not None else 'unfiltered'} filters={filters}", flush=True)

    # ── Retrieve + synthesize in executor (LlamaIndex is sync) ───────────────
    def _run_query():
        from llama_index.core.response_synthesizers import get_response_synthesizer

        retriever = entry["index"].as_retriever(
            similarity_top_k=top_k,
            similarity_cutoff=cutoff,
            filters=filters,
        )
        nodes_with_scores = retriever.retrieve(question)
        print(f"[_run_query] retrieved {len(nodes_with_scores)} nodes, filters={filters}", flush=True)

        # Synthesize answer from the filtered nodes directly
        synthesizer = get_response_synthesizer()
        response = synthesizer.synthesize(question, nodes=nodes_with_scores)

        return str(response), nodes_with_scores

    loop = asyncio.get_event_loop()
    try:
        answer, nodes_with_scores = await loop.run_in_executor(None, _run_query)
    except Exception as e:
        logging.error("Query failed: %s", e, exc_info=True)
        return jsonify({"error": "Query failed"}), 500

    # ── Build sources ─────────────────────────────────────────────────────────
    sources = []
    seen: set[str] = set()

    for nws in nodes_with_scores:
        node     = getattr(nws, "node", nws)
        meta     = getattr(node, "metadata", {}) or {}
        text     = (getattr(node, "text", None) or "").strip()
        chunk_id = getattr(node, "id_", "") or getattr(node, "node_id", "")

        if chunk_id in seen:
            continue
        seen.add(chunk_id)

        sources.append({
            "filename":         meta.get("filename", "unknown"),
            "tittel":           meta.get("tittel", ""),
            "publisert_av":     meta.get("publisert_av", ""),
            "publisert_arstall":meta.get("publisert_arstall"),
            "type_kilde":       meta.get("type_kilde", ""),
            "malgruppe":        meta.get("malgruppe", ""),
            "segment":          meta.get("segment", ""),
            "dokumentkategori": meta.get("dokumentkategori", ""),
            "kilde_url":        meta.get("kilde_url", ""),
            "page_number":      meta.get("page_label") or meta.get("page"),
            "score":            round(float(getattr(nws, "score", 0.0)), 4),
            "excerpt":          text[:300],
            # Deep link to the cited material in the original source.
            "deep_link":        citation_link(
                meta.get("url"), meta.get("kilde_url"), meta.get("kilde_type"),
                meta.get("page_label") or meta.get("page"), text),
        })

    return jsonify({
        "question": question,
        "filters":  body.get("filters") or {},
        "answer":   answer,
        "sources":  sources,
    })
