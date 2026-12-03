"""Skills at query time: the list a bank offers, and POST /skill/query."""
import asyncio
import logging
import os

from llama_index.core.vector_stores import FilterOperator, MetadataFilter
from quart import Blueprint, jsonify, request

from server import config, state
from server.retrieval.citations import citation_link
from server.retrieval.filters import build_filters, combine_and
from server.skills.service import (
    DEFAULT_SKILL_TOP_K,
    MAX_SKILL_TOP_K,
    SKILL_CHAT_NOTE,
    SKILL_CONDENSE_PROMPT,
    SKILL_DIALOG_NOTE,
    SKILL_GROUNDING,
    skill_history,
)
from server.storage import doc_store, settings

bp = Blueprint("skills", __name__)


@bp.post("/skill/query")
async def skill_query():
    """Answer a question with a skill: one search across the bank, then the
    skill's prompt over the passages found.

    A skill marked `dialog` may also ask the user back instead of answering.

    Body: {skill, question, index_name, filters?, language?, history?, top_k?}.
    `top_k` overrides the skill's own number of passages (capped at
    MAX_SKILL_TOP_K). The passages are numbered in the prompt and returned in that order as `sources`,
    so an answer's [n] points at sources[n-1].

    `history` ([{question, answer}], oldest first) makes it a conversation: the
    server keeps no session — the client sends the earlier turns. A follow-up is
    then rewritten into a standalone search before retrieval, and the earlier
    turns go to the model as context."""
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    from aggregate_workflow import LANGUAGES, DEFAULT_LANGUAGE, _doc_link

    body = await request.get_json(force=True) or {}
    st = state.current()  # resolved here, not in the executor thread below
    index_name, entry, err = st.indexes.index_or_error(body.get("index_name"))
    if err:
        return err

    key = (body.get("skill") or "").strip()
    with settings.skills.lock:
        skill = settings.skills.load().get(key)
    if not skill:
        return jsonify({"error": f"Ukjent skill: {key}"}), 404
    if index_name not in (skill.get("banks") or []):
        return jsonify({"error": f"Skillen «{skill.get('label') or key}» er ikke slått på for denne dokumentbanken."}), 400

    question = (body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Skriv et spørsmål — en skill svarer på spørsmålet, den har ingen egen oppgave å kjøre."}), 400

    # The skill's own top_k unless the request asks for another, within 1–MAX.
    top_k = int(skill.get("top_k") or DEFAULT_SKILL_TOP_K)
    if body.get("top_k") is not None:
        try:
            top_k = int(body["top_k"])
        except (TypeError, ValueError):
            return jsonify({"error": "«top_k» må være et tall."}), 400
    top_k = max(1, min(MAX_SKILL_TOP_K, top_k))
    user_filters = build_filters(body.get("filters") or {})
    active = doc_store.active_filenames(index_name)
    active_filter = None
    if active is not None:
        if not active:
            return jsonify({"question": question, "skill": key, "index_name": index_name,
                            "answer": "Ingen aktive dokumenter i dokumentbanken.", "sources": []})
        active_filter = MetadataFilter(key="filename", value=active, operator=FilterOperator.IN)
    filters = combine_and(user_filters, active_filter)

    # The stored entry for each chunk's document, for its title and link.
    bank_entries = list((await doc_store.read()).get(index_name) or [])
    entry_by_file = {}
    for e in bank_entries:
        k = e.get("url") or os.path.basename((e.get("filnavn") or "").replace("\\", os.sep))
        if k:
            entry_by_file[k] = e

    name, endonym = LANGUAGES.get(body.get("language") or DEFAULT_LANGUAGE, LANGUAGES[DEFAULT_LANGUAGE])
    language = name if name == endonym else f"{name} ({endonym})"
    history = skill_history(body.get("history"))
    dialog = bool(skill.get("dialog"))
    system = (skill["prompt"] + SKILL_GROUNDING + (SKILL_CHAT_NOTE if history else "")
              + (SKILL_DIALOG_NOTE if dialog else "")
              + f"\n\nSPRÅK: Skriv svaret på {language}.")

    def _search_query():
        # "Hva med det andre?" finds nothing on its own; spell it out first.
        if not history:
            return question
        convo = "\n\n".join(f"Spørsmål: {q}\nSvar: {a[:800]}" for q, a in history)
        try:
            out = st.llm.extract.invoke([
                SystemMessage(content=SKILL_CONDENSE_PROMPT),
                HumanMessage(content=f"Samtalen så langt:\n\n{convo}\n\nOppfølgingsspørsmål: {question}"),
            ])
            rewritten = (out.content or "").strip().strip('"«»').strip()
            return rewritten[:500] or question
        except Exception as e:
            logging.warning("Skill follow-up rewrite failed, searching the question as asked: %s", e)
            return question

    def _run():
        search_query = _search_query()
        retriever = entry["index"].as_retriever(
            similarity_top_k=top_k, similarity_cutoff=config.SIMILARITY_CUTOFF, filters=filters)
        nodes = retriever.retrieve(search_query)
        sources, blocks, seen = [], [], set()
        for nws in nodes:
            node = getattr(nws, "node", nws)
            chunk_id = getattr(node, "id_", "") or getattr(node, "node_id", "")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            meta = getattr(node, "metadata", {}) or {}
            text = (getattr(node, "text", None) or "").strip()
            filename = meta.get("filename", "")
            doc = entry_by_file.get(filename) or {}
            tittel = doc.get("tittel") or meta.get("tittel") or filename
            page = meta.get("page_label") or meta.get("page")
            n = len(sources) + 1
            where = f", s. {page}" if page and str(filename).lower().endswith(".pdf") else ""
            blocks.append(f"[{n}] {tittel}{where}\n{text}")
            sources.append({
                "n":                 n,
                "filename":          filename,
                "tittel":            tittel,
                "publisert_av":      doc.get("publisert_av") or meta.get("publisert_av", ""),
                "publisert_arstall": doc.get("publisert_arstall") or meta.get("publisert_arstall"),
                "kilde_url":         doc.get("kilde_url") or meta.get("kilde_url", ""),
                "doc_link":          _doc_link(doc, index_name) if doc else "",
                "page_number":       page,
                "score":             round(float(getattr(nws, "score", 0.0) or 0.0), 4),
                "excerpt":           text[:600],
                "deep_link":         citation_link(
                    meta.get("url"), meta.get("kilde_url"), meta.get("kilde_type"), page, text),
            })
        if not blocks and not dialog:
            return "Fant ingen tekst i dokumentbanken som ligner nok på spørsmålet til å svare.", sources, search_query
        if blocks:
            prompt = f"Spørsmål: {question}\n\nUtdrag fra dokumentbanken:\n\n" + "\n\n".join(blocks)
        else:
            # A dialogbasert skill gets to ask what the user is after instead.
            prompt = (f"Spørsmål: {question}\n\nSøket fant ingen utdrag i dokumentbanken som ligner nok på "
                      "spørsmålet. Du har derfor ikke noe kildegrunnlag for et faglig svar nå.")
        messages = [SystemMessage(content=system)]
        for q, a in history:
            messages += [HumanMessage(content=q), AIMessage(content=a)]
        messages.append(HumanMessage(content=prompt))
        response = st.llm.extract.invoke(messages)
        return (response.content or "").strip(), sources, search_query

    loop = asyncio.get_event_loop()
    try:
        answer, sources, search_query = await loop.run_in_executor(None, _run)
    except Exception as e:
        logging.error("Skill query failed: %s", e, exc_info=True)
        return jsonify({"error": "Søket med skillen feilet."}), 500

    return jsonify({
        "question":    question,
        "skill":       key,
        "skill_label": skill.get("label") or key,
        "index_name":  index_name,
        "filters":     body.get("filters") or {},
        "answer":      answer,
        "sources":     sources,
        # What was actually searched — differs from `question` for a follow-up.
        "search_query": search_query,
        "turn":        len(history) + 1,
        "dialog":      dialog,
    })


@bp.get("/skills")
async def list_bank_skills():
    """The skills one bank offers, with the instructions each one runs on: its
    own prompt, and the fixed text the server always adds after it (so the
    search view can show the user what the model is told)."""
    name = request.args.get("index_name", "")
    with settings.skills.lock:
        skills = settings.skills.load()
    out = [
        {"key": k, "label": s.get("label") or k, "description": s.get("description", ""),
         "dialog": bool(s.get("dialog")),
         "top_k": int(s.get("top_k") or DEFAULT_SKILL_TOP_K),
         "prompt": s.get("prompt", ""),
         "fixed": (SKILL_GROUNDING + (SKILL_DIALOG_NOTE if s.get("dialog") else "")).strip()}
        for k, s in skills.items() if name in (s.get("banks") or [])
    ]
    out.sort(key=lambda s: s["label"].casefold())
    return jsonify(out)
