"""Characterization: /skill/query (used by the client) and /query (unused)."""
import json

import pytest

from tests.conftest import BANK, DOCS, write_store

SKILL = {"label": "Testskill", "prompt": "Du svarer kort.", "top_k": 1, "banks": [BANK]}


@pytest.fixture
def skills(paths):
    data = {"test": dict(SKILL), "dialog": {**SKILL, "label": "Dialog", "dialog": True},
            "annen_bank": {**SKILL, "banks": ["x"]}}
    (paths.settings_dir / "skills.json").write_text(json.dumps(data), encoding="utf-8")
    return data


# ── /skill/query ──────────────────────────────────────────────────────────────

async def test_skill_query_while_loading_is_503(client, skills):
    resp = await client.post("/skill/query", json={"skill": "test", "question": "q", "index_name": BANK})
    assert resp.status_code == 503
    body = await resp.get_json()
    assert body["error"] == "server_not_ready"
    assert set(body) == {"error", "ready", "status", "message", "expected", "loaded", "failed"}


async def test_skill_query_unknown_bank_is_503_without_fallback(client, skills, built_bank):
    resp = await client.post("/skill/query", json={"skill": "test", "question": "q", "index_name": "annen"})
    assert resp.status_code == 503
    body = await resp.get_json()
    assert body["error"] == "index_not_loaded"
    assert body["loaded"] == [built_bank]


@pytest.mark.parametrize("payload,status,fragment", [
    ({"skill": "finnes_ikke", "question": "q"}, 404, "Ukjent skill"),
    ({"skill": "annen_bank", "question": "q"}, 400, "er ikke slått på"),
    ({"skill": "test", "question": "  "}, 400, "Skriv et spørsmål"),
])
async def test_skill_query_validation(client, skills, built_bank, payload, status, fragment):
    resp = await client.post("/skill/query", json={**payload, "index_name": built_bank})
    assert resp.status_code == status
    assert fragment in (await resp.get_json())["error"]


async def test_skill_query_answer_and_sources(client, skills, built_bank, fake_llm):
    resp = await client.post("/skill/query", json={
        "skill": "test", "question": "Hva lager sjokoladefabrikken?", "index_name": built_bank,
        "language": "en"})
    assert resp.status_code == 200
    body = await resp.get_json()
    assert set(body) == {"question", "skill", "skill_label", "index_name", "filters", "answer",
                         "sources", "search_query", "turn", "dialog"}
    assert body["answer"] == "Kort svar basert på utdragene [1]."
    assert body["skill"] == "test" and body["skill_label"] == "Testskill"
    assert body["search_query"] == "Hva lager sjokoladefabrikken?"
    assert body["turn"] == 1 and body["dialog"] is False and body["filters"] == {}

    assert len(body["sources"]) == 1  # top_k from the skill
    src = body["sources"][0]
    assert set(src) == {"n", "filename", "tittel", "publisert_av", "publisert_arstall", "kilde_url",
                        "doc_link", "page_number", "score", "excerpt", "deep_link"}
    assert src["n"] == 1
    assert src["filename"] == DOCS[0]["file"]  # the fake embedding retrieves by shared words
    assert src["tittel"] == DOCS[0]["tittel"]
    assert src["page_number"] == "1"
    assert src["doc_link"].startswith("/document/file?index_name=testbank&key=")
    assert src["deep_link"] == ""

    # One LLM call: system = skill prompt + grounding + language; human = numbered passages.
    (messages,) = fake_llm.calls
    system, human = messages[0].content, messages[-1].content
    assert system.startswith("Du svarer kort.")
    assert "KILDEGRUNNLAG" in system and system.endswith("SPRÅK: Skriv svaret på engelsk (English).")
    assert human.startswith("Spørsmål: Hva lager sjokoladefabrikken?")
    assert "[1] Rapport om sjokoladefabrikk, s. 1" in human


async def test_skill_query_follow_up_rewrites_search(client, skills, built_bank, fake_llm):
    history = [{"question": "Hva lager fabrikken?", "answer": "Sjokolade [1]."}, {"question": "", "answer": "x"}]
    body = await (await client.post("/skill/query", json={
        "skill": "test", "question": "Og hvem jobber der?", "index_name": built_bank,
        "history": history})).get_json()
    assert body["turn"] == 2  # the empty turn is dropped
    assert body["search_query"] == "omskrevet søk om sjokoladefabrikk"
    rewrite, answer = fake_llm.calls
    # Earlier turns go to the model with their [n] markers stripped.
    assert [m.content for m in answer[1:3]] == ["Hva lager fabrikken?", "Sjokolade."]
    assert "SAMTALE" in answer[0].content


async def test_skill_query_no_active_documents(client, qs, skills, built_bank, paths):
    write_store(paths, {built_bank: []})
    body = await (await client.post("/skill/query", json={
        "skill": "test", "question": "q", "index_name": built_bank})).get_json()
    assert body == {"question": "q", "skill": "test", "index_name": built_bank,
                    "answer": "Ingen aktive dokumenter i dokumentbanken.", "sources": []}


async def test_skill_query_filter_without_match_answers_without_llm(client, skills, built_bank, fake_llm):
    body = await (await client.post("/skill/query", json={
        "skill": "test", "question": "q", "index_name": built_bank,
        "filters": {"publisert_av": "Ingen slik utgiver"}})).get_json()
    assert body["sources"] == []
    assert body["answer"].startswith("Fant ingen tekst i dokumentbanken")
    assert fake_llm.calls == []


async def test_skill_query_llm_failure_is_500(client, skills, built_bank, fake_llm):
    def boom(messages):
        raise RuntimeError("azure nede")
    fake_llm.responder = boom
    resp = await client.post("/skill/query", json={"skill": "test", "question": "q", "index_name": built_bank})
    assert resp.status_code == 500
    assert await resp.get_json() == {"error": "Søket med skillen feilet."}


# ── /query (not used by the client) ───────────────────────────────────────────

async def test_query_answer_shape(client, built_bank):
    resp = await client.post("/query", json={"question": "sykkelverksted dekk", "index_name": built_bank,
                                             "top_k": 1})
    assert resp.status_code == 200
    body = await resp.get_json()
    assert set(body) == {"question", "filters", "answer", "sources"}
    assert isinstance(body["answer"], str) and body["answer"]
    (src,) = body["sources"]
    assert src["filename"] == DOCS[1]["file"]
    assert set(src) == {"filename", "tittel", "publisert_av", "publisert_arstall", "type_kilde",
                        "malgruppe", "segment", "dokumentkategori", "kilde_url", "page_number",
                        "score", "excerpt", "deep_link"}


async def test_query_validation(client, built_bank):
    resp = await client.post("/query", json={"index_name": built_bank})
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Missing 'question' in request body"}
    # No index requested → first loaded index.
    resp = await client.post("/query", json={"question": "sjokolade"})
    assert resp.status_code == 200


@pytest.mark.parametrize("payload", [{"top_k": "fem"}, {"top_k": 0}, {"top_k": 10_000},
                                     {"cutoff": "lav"}, {"cutoff": 2}, {"cutoff": "nan"}])
async def test_query_bad_numbers_are_400(client, built_bank, payload):
    resp = await client.post("/query", json={"question": "sjokolade", "index_name": built_bank, **payload})
    assert resp.status_code == 400


async def test_query_does_not_log_the_question(client, built_bank, caplog, capsys):
    import logging
    caplog.set_level(logging.INFO)
    secret = "Hvordan har Kari Nordmann det etter operasjonen?"
    resp = await client.post("/query", json={"question": secret, "index_name": built_bank})
    assert resp.status_code == 200
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().out


# ── top_k override and /skills instructions (ported from main, cd80c83) ───────

async def test_skill_query_top_k_override(client, skills, built_bank, fake_llm):
    body = await (await client.post("/skill/query", json={
        "skill": "test", "question": "Hva lager sjokoladefabrikken?", "index_name": built_bank,
        "top_k": 2})).get_json()
    assert len(body["sources"]) == 2  # the skill's own top_k is 1


async def test_skill_query_top_k_must_be_a_number(client, skills, built_bank):
    resp = await client.post("/skill/query", json={
        "skill": "test", "question": "q", "index_name": built_bank, "top_k": "mange"})
    assert resp.status_code == 400
    assert "top_k" in (await resp.get_json())["error"]


async def test_list_skills_includes_instructions(client, skills):
    from server.skills.service import SKILL_DIALOG_NOTE, SKILL_GROUNDING
    listed = {s["key"]: s for s in await (await client.get(f"/skills?index_name={BANK}")).get_json()}
    assert set(listed) == {"test", "dialog"}
    assert listed["test"]["top_k"] == 1 and listed["test"]["prompt"] == "Du svarer kort."
    assert listed["test"]["fixed"] == SKILL_GROUNDING.strip()
    assert listed["dialog"]["fixed"] == (SKILL_GROUNDING + SKILL_DIALOG_NOTE).strip()


async def test_skill_query_top_k_cap_is_100(client, skills, built_bank, monkeypatch):
    from server.skills import service
    assert service.MAX_SKILL_TOP_K == 100
    seen = []
    import llama_index.core.indices.vector_store.base as vsb
    orig = vsb.VectorStoreIndex.as_retriever
    def spy(self, **kw):
        seen.append(kw.get("similarity_top_k"))
        return orig(self, **kw)
    monkeypatch.setattr(vsb.VectorStoreIndex, "as_retriever", spy)
    for asked, used in ((100, 100), (150, 100)):
        resp = await client.post("/skill/query", json={
            "skill": "test", "question": "q", "index_name": built_bank, "top_k": asked})
        assert resp.status_code == 200
        assert seen[-1] == used
