"""Characterization: /admin/query-types* and /admin/skills*."""
import json

import pytest

from tests.conftest import BANK
import aggregate_workflow

CUSTOM = {"key": "min_mal", "label": "Min mal", "extract_system": "Finn funn.",
          "aggregate_system": 'Svar som JSON: {{"items": []}}'}

WIZARD = {
    "oppdrag": "Finn risikoer i dokumentet.",
    "agg_oppdrag": "Slå sammen risikoene.",
    "agg_regler": ["monstre", "kilder"],
    "doc_fields": [{"key": "risikoer", "label": "Risikoer"}],
    "agg_item_fields": [{"key": "tiltak", "label": "Tiltak"}],
}


# ── List / create / update / builtin / delete ─────────────────────────────────

async def test_list_query_types_builtins_first(client, qs):
    await client.post("/admin/query-types", json=CUSTOM)
    rows = (await (await client.get("/admin/query-types")).get_json())["query_types"]
    keys = [r["key"] for r in rows]
    assert keys == sorted(aggregate_workflow.QUERY_TYPES) + ["min_mal"]
    builtin = rows[0]
    assert builtin["builtin"] is True and builtin["editable"] is False and builtin["custom"] is False
    custom = rows[-1]
    assert custom == {
        "key": "min_mal", "custom": True, "builtin": False, "editable": True, "has_override": False,
        "label": "Min mal", "description": "", "default_question": "",
        "extract_system": "Finn funn.", "aggregate_system": CUSTOM["aggregate_system"],
        "structured": False, "wizard": None,
    }


async def test_create_query_type_fills_templates_from_free(client, qs):
    resp = await client.post("/admin/query-types", json={**CUSTOM, "key": "MIN_MAL"})  # lowercased
    assert resp.status_code == 200
    body = await resp.get_json()
    assert body["ok"] is True and body["key"] == "min_mal"
    qt = body["query_type"]
    assert qt["extract_prompt"] == aggregate_workflow.QUERY_TYPES["free"]["extract_prompt"]
    assert qt["aggregate_prompt"] == aggregate_workflow.QUERY_TYPES["free"]["aggregate_prompt"]
    assert (await client.post("/admin/query-types", json=CUSTOM)).status_code == 409


@pytest.mark.parametrize("payload,status", [
    ({**CUSTOM, "key": "free"}, 400),                         # built-in key
    ({**CUSTOM, "key": "med mellomrom"}, 400),                # invalid key
    ({"key": "uten_tekst", "label": "x"}, 400),               # missing required fields
    ({**CUSTOM, "aggregate_system": '{"items": []}'}, 400),   # single braces
    ({**CUSTOM, "copy_from": "finnes_ikke"}, 400),
])
async def test_create_query_type_validation(client, payload, status):
    assert (await client.post("/admin/query-types", json=payload)).status_code == status


async def test_create_query_type_copy_from_structured(client, qs):
    # Built-ins carry no label (labels live in the client), so a copy needs one.
    resp = await client.post("/admin/query-types", json={"key": "kopi", "copy_from": "strategisk_risiko"})
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Mangler: label"}
    resp = await client.post("/admin/query-types", json={"key": "kopi", "copy_from": "strategisk_risiko",
                                                         "label": "Kopi"})
    qt = (await resp.get_json())["query_type"]
    assert qt["structured"] is True
    assert qt["extract_system"] == aggregate_workflow.QUERY_TYPES["strategisk_risiko"]["extract_system"]


async def test_create_query_type_from_wizard(client):
    resp = await client.post("/admin/query-types", json={"key": "veiviser", "label": "V", "wizard": WIZARD})
    assert resp.status_code == 200, await resp.get_json()
    qt = (await resp.get_json())["query_type"]
    assert qt["structured"] is True
    assert qt["agg_items_key"] == "temaer"
    assert [f["key"] for f in qt["doc_fields"]] == ["risikoer"]
    assert qt["wizard"]["oppdrag"] == WIZARD["oppdrag"]


async def test_compose_query_type(client):
    resp = await client.post("/admin/query-types/compose", json={"wizard": WIZARD})
    body = await resp.get_json()
    assert resp.status_code == 200
    assert set(body) == {"ok", "extract_system", "extract_prompt", "aggregate_system", "aggregate_prompt"}
    assert "Finn risikoer i dokumentet." in body["extract_system"]
    resp = await client.post("/admin/query-types/compose", json={"wizard": {"oppdrag": "x"}})
    assert resp.status_code == 400


async def test_suggest_query_type_uses_llm(client, fake_llm):
    resp = await client.post("/admin/query-types/suggest", json={"label": "L", "description": "Finn ting"})
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": True, "extract_system": "Finn funn. Svar med punktliste.",
                                     "aggregate_system": 'Svar som JSON: {{"items": []}}',
                                     "default_question": "Hva finnes?"}
    assert (await client.post("/admin/query-types/suggest", json={"label": "L"})).status_code == 400


async def test_suggest_query_type_llm_failure_is_502(client, fake_llm):
    fake_llm.responder = lambda messages: "ikke json"
    resp = await client.post("/admin/query-types/suggest", json={"description": "x"})
    assert resp.status_code == 502


async def test_update_query_type(client):
    await client.post("/admin/query-types", json=CUSTOM)
    resp = await client.put("/admin/query-types/min_mal", json={"label": "Nytt navn", "ukjent": "x"})
    body = await resp.get_json()
    assert body["ok"] is True and body["query_type"] == "min_mal"
    assert body["effective"]["label"] == "Nytt navn"
    assert body["effective"]["custom"] is True
    assert "ukjent" not in body["effective"]

    assert (await client.put("/admin/query-types/min_mal", json={"label": ""})).status_code == 400
    assert (await client.put("/admin/query-types/finnes_ikke", json={})).status_code == 404
    resp = await client.put("/admin/query-types/free", json={"label": "x"})
    assert resp.status_code == 403


async def test_builtin_toggle_locks_and_unlocks(client):
    await client.post("/admin/query-types", json=CUSTOM)
    resp = await client.post("/admin/query-types/min_mal/builtin", json={"builtin": True})
    assert await resp.get_json() == {"ok": True, "query_type": "min_mal", "builtin": True}
    assert (await client.put("/admin/query-types/min_mal", json={"label": "x"})).status_code == 403
    assert (await client.delete("/admin/query-types/min_mal")).status_code == 403
    rows = (await (await client.get("/admin/query-types")).get_json())["query_types"]
    row = next(r for r in rows if r["key"] == "min_mal")
    assert row["builtin"] is True and row["editable"] is False

    resp = await client.post("/admin/query-types/min_mal/builtin", json={"builtin": False})
    assert (await resp.get_json())["builtin"] is False
    assert (await client.put("/admin/query-types/min_mal", json={"label": "x"})).status_code == 200

    assert (await client.post("/admin/query-types/free/builtin", json={})).status_code == 400
    assert (await client.post("/admin/query-types/nei/builtin", json={})).status_code == 404


async def test_delete_custom_query_type_unpins_from_banks(client, paths, seeded_bank):
    await client.post("/admin/query-types", json=CUSTOM)
    await client.put(f"/admin/index-query-types/{seeded_bank}", json={"query_types": ["free", "min_mal"]})
    resp = await client.delete("/admin/query-types/min_mal")
    assert await resp.get_json() == {"ok": True, "query_type": "min_mal", "deleted": True}
    assert await (await client.get("/admin/index-query-types")).get_json() == {seeded_bank: ["free"]}
    assert (await client.delete("/admin/query-types/min_mal")).status_code == 404


async def test_delete_builtin_resets_override(client, qs, paths):
    (paths.settings_dir / "query_type_prompts.json").write_text(json.dumps({"free": {"extract_system": "Gammel"}}))
    assert (await (await client.get("/query-types")).get_json())["free"]["extract_system"] == "Gammel"
    resp = await client.delete("/admin/query-types/free")
    body = await resp.get_json()
    assert body["ok"] is True and body["reset"] is True
    assert body["effective"]["extract_system"] == aggregate_workflow.QUERY_TYPES["free"]["extract_system"]
    body = await (await client.delete("/admin/query-types/free")).get_json()
    assert body["reset"] is False


# ── Skills ────────────────────────────────────────────────────────────────────

SKILL_MD = """---
name: Ammeveileder
description: Svarer om amming
top_k: 150
dialog: ja
---
Du er en hjelpsom veileder.
"""


async def test_skill_crud(client, paths):
    resp = await client.post("/admin/skills", json={"label": "Første skill", "prompt": "Svar kort.",
                                                    "banks": [BANK, BANK, "", 3]})
    body = await resp.get_json()
    assert resp.status_code == 200
    assert body == {"ok": True, "key": "forste_skill", "skill": {
        "key": "forste_skill", "label": "Første skill", "prompt": "Svar kort.", "top_k": 10,
        "dialog": False, "banks": [BANK], "description": ""}}

    # Same label again → a suffixed key.
    body = await (await client.post("/admin/skills", json={"label": "Første skill", "prompt": "p"})).get_json()
    assert body["key"] == "forste_skill_2"

    listed = (await (await client.get("/admin/skills")).get_json())["skills"]
    assert [s["key"] for s in listed] == ["forste_skill", "forste_skill_2"]

    resp = await client.put("/admin/skills/forste_skill", json={"description": "Ny", "top_k": 0})
    skill = (await resp.get_json())["skill"]
    assert skill["description"] == "Ny" and skill["top_k"] == 1 and skill["banks"] == [BANK]

    assert await (await client.delete("/admin/skills/forste_skill")).get_json() == {"ok": True, "key": "forste_skill"}
    assert (await client.delete("/admin/skills/forste_skill")).status_code == 404
    assert (await client.put("/admin/skills/forste_skill", json={})).status_code == 404


async def test_skill_from_markdown(client):
    body = await (await client.post("/admin/skills", json={"markdown": SKILL_MD, "banks": [BANK]})).get_json()
    assert body["key"] == "ammeveileder"
    assert body["skill"] == {"key": "ammeveileder", "label": "Ammeveileder", "description": "Svarer om amming",
                             "prompt": "Du er en hjelpsom veileder.", "top_k": 100, "dialog": True,
                             "banks": [BANK]}
    # Without front matter the first heading names it.
    body = await (await client.post("/admin/skills", json={"markdown": "# Tittel\nGjør noe."})).get_json()
    assert body["skill"]["label"] == "Tittel"
    assert body["skill"]["prompt"] == "# Tittel\nGjør noe."


@pytest.mark.parametrize("payload,status", [
    ({"prompt": "p"}, 400),                                  # no label
    ({"label": "x"}, 400),                                   # no prompt
    ({"label": "x", "prompt": "p", "top_k": "mange"}, 400),
    ({"label": "x", "prompt": "p", "banks": "a"}, 400),
    ({"label": "x", "prompt": "p" * 30001}, 400),
    ({"label": "x", "prompt": "p", "key": "Ugyldig!"}, 400),
])
async def test_skill_validation(client, payload, status):
    assert (await client.post("/admin/skills", json=payload)).status_code == status


async def test_skill_explicit_key_conflict(client):
    await client.post("/admin/skills", json={"label": "x", "prompt": "p", "key": "min_skill"})
    resp = await client.post("/admin/skills", json={"label": "y", "prompt": "p", "key": "min_skill"})
    assert resp.status_code == 409
