"""Opt-in round trips against the real Azure OpenAI (embeddings + chat).

Skipped by default; run with `-m azure`. Needs the AZURE_OPENAI_* settings in
.env (the conftest reads them before replacing the process env with dummies).
Builds a two-document bank in a tmp dir, so nothing in Azure is written to.
"""
import json

import pytest

from tests.conftest import BANK, DOCS, REAL_AZURE_ENV, poll_build

pytestmark = pytest.mark.azure


@pytest.fixture
def azure_models(qs, monkeypatch):
    if not REAL_AZURE_ENV.get("AZURE_OPENAI_ENDPOINT"):
        pytest.skip("no AZURE_OPENAI_* settings in .env")
    for k, v in REAL_AZURE_ENV.items():
        monkeypatch.setenv(k, v)

    import os
    from llama_index.core import Settings
    from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
    from llama_index.llms.azure_openai import AzureOpenAI

    # Same construction as query_server's import-time bootstrap.
    monkeypatch.setattr(Settings, "embed_model", AzureOpenAIEmbedding(
        model=os.getenv("AZURE_OPENAI_EMBEDDINGS_MODEL"),
        deployment_name=os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT"),
        api_key=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_EMBEDDINGS_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_VERSION"),
    ))
    monkeypatch.setattr(Settings, "llm", AzureOpenAI(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=0.0,
    ))
    monkeypatch.setattr(qs, "_extract_llm", qs._chat_llm(os.getenv("AZURE_OPENAI_EXTRACT_DEPLOYMENT")))
    monkeypatch.setattr(qs, "_aggregate_llm", qs._chat_llm(os.getenv("AZURE_OPENAI_AGGREGATE_DEPLOYMENT")))
    return qs


@pytest.fixture
async def azure_bank(client, azure_models, seeded_bank):
    """The two fixture PDFs, built through /admin/reindex with real embeddings."""
    resp = await client.post(f"/admin/reindex?index_name={seeded_bank}")
    job = await poll_build(client, (await resp.get_json())["job_id"], timeout=180)
    assert job["status"] == "done", job
    assert (await (await client.get("/health")).get_json())["ready"] is True
    return seeded_bank


async def test_azure_skill_query_round_trip(client, paths, azure_bank):
    (paths.settings_dir / "skills.json").write_text(json.dumps({
        "kort": {"label": "Kort svar", "prompt": "Svar kort og presist på norsk.",
                 "top_k": 2, "banks": [BANK]}}), encoding="utf-8")
    resp = await client.post("/skill/query", json={
        "skill": "kort", "question": "Hva reparerer sykkelverkstedet?", "index_name": azure_bank})
    assert resp.status_code == 200, await resp.get_data(as_text=True)
    body = await resp.get_json()
    assert body["sources"][0]["filename"] == DOCS[1]["file"]  # real embeddings rank it first
    answer = body["answer"].lower()
    assert answer
    assert any(w in answer for w in ("dekk", "kjede", "brems")), body["answer"]


async def test_azure_query_round_trip(client, azure_bank):
    resp = await client.post("/query", json={"question": "Hva produserer sjokoladefabrikken?",
                                             "index_name": azure_bank, "top_k": 1})
    assert resp.status_code == 200, await resp.get_data(as_text=True)
    body = await resp.get_json()
    assert body["sources"][0]["filename"] == DOCS[0]["file"]
    assert any(w in body["answer"].lower() for w in ("kakao", "sukker", "sjokolade")), body["answer"]
