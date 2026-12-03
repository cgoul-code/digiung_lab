"""Characterization: read-only public endpoints and per-user history."""
import base64
import json

import pytest

from tests.conftest import BANK, DOCS, write_store
from server import config
from server.state import current as current_state
from server.retrieval.filters import FILTERABLE_FIELDS
import aggregate_workflow


# ── Entry point ───────────────────────────────────────────────────────────────

def test_query_server_module_builds_the_app(monkeypatch):
    """`hypercorn query_server:app` (startup.sh) needs a module-level app."""
    import importlib
    import sys

    from quart import Quart
    from server import state

    monkeypatch.setattr(state, "_current", None)  # put back what import installs
    monkeypatch.delitem(sys.modules, "query_server", raising=False)
    query_server = importlib.import_module("query_server")
    assert isinstance(query_server.app, Quart)
    assert query_server.app.extensions["digiung"] is state.current()
    rules = {r.rule for r in query_server.app.url_map.iter_rules()}
    assert {"/health", "/query", "/aggregate/stream", "/admin/reindex"} <= rules


def test_create_app_builds_the_chat_models_up_front(qs, monkeypatch):
    """A bad deployment setting stops the server at startup, as before the
    split; models handed in (as the tests do) are kept."""
    from server import create_app, llm
    from server.state import AppState

    built = []
    monkeypatch.setattr(llm, "chat_llm", lambda deployment: built.append(deployment) or f"model:{deployment}")
    monkeypatch.setenv("AZURE_OPENAI_EXTRACT_DEPLOYMENT", "ext")
    monkeypatch.setenv("AZURE_OPENAI_AGGREGATE_DEPLOYMENT", "agg")
    app = create_app(AppState())
    models = app.extensions["digiung"].llm
    assert built == ["ext", "agg"]
    assert (models.extract, models.aggregate) == ("model:ext", "model:agg")
    app.extensions["digiung"].jobs.shutdown()

    kept = llm.LLMProvider(extract="e", aggregate="a")
    create_app(AppState(llm=kept)).extensions["digiung"].jobs.shutdown()
    assert built == ["ext", "agg"] and (kept.extract, kept.aggregate) == ("e", "a")

    def broken(deployment):
        raise ValueError("ukjent deployment")
    monkeypatch.setattr(llm, "chat_llm", broken)
    with pytest.raises(ValueError, match="ukjent deployment"):
        create_app(AppState())


# ── /health ───────────────────────────────────────────────────────────────────

HEALTH_KEYS = {"status", "ready", "message", "expected", "loaded", "failed", "indexes_loaded",
               "config_warnings"}


async def test_health_while_loading(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = await resp.get_json()
    assert set(body) == HEALTH_KEYS
    assert body["status"] == "loading"
    assert body["ready"] is False
    assert body["indexes_loaded"] == []


async def test_health_no_indexes_is_error_but_200(client, qs):
    await current_state().indexes.load_all()  # empty INDEX_STORAGE, no store
    body = await (await client.get("/health")).get_json()
    assert body["status"] == "error"
    assert body["ready"] is False
    assert body["message"] == "Ingen indekser funnet å laste."


async def test_health_ready_after_load(client, built_bank):
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = await resp.get_json()
    assert body == {
        "status": "ready", "ready": True, "message": "",
        "expected": [BANK], "loaded": [BANK], "failed": {}, "indexes_loaded": [BANK],
        "config_warnings": [],
    }


async def test_health_reports_config_warnings(client, qs, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_WARNINGS", ["DATA_DIR er ikke satt: ..."])
    body = await (await client.get("/health")).get_json()
    assert body["config_warnings"] == ["DATA_DIR er ikke satt: ..."]


def test_config_warnings_in_azure(qs):
    assert config.config_warnings({}, local=True) == []
    full = {"DOCUMENT_STORE_PATH": "/m/d.json", "INDEX_STORAGE": "/m/i", "DATA_DIR": "/m/data"}
    assert config.config_warnings(full, local=False) == []
    warnings = config.config_warnings({"INDEX_STORAGE": "/m/i"}, local=False)
    assert [w.split(" ")[0] for w in warnings] == ["DOCUMENT_STORE_PATH", "DATA_DIR", "SETTINGS_DIR"]
    assert config.config_warnings({**full, "DOCUMENT_STORE_PATH": ""}, local=False)[0].startswith(
        "DOCUMENT_STORE_PATH")


def test_exporter_log_stays_off_the_root_logger(monkeypatch):
    """The Azure Monitor exporter's own log lines must never reach the root
    logger (they'd be exported as telemetry and logged again), even when
    something attached a handler to it before the app was made."""
    import logging

    exporter_log = logging.getLogger("azure.monitor.opentelemetry.exporter")
    attached = logging.NullHandler()
    monkeypatch.setattr(exporter_log, "handlers", [attached])
    monkeypatch.setattr(exporter_log, "propagate", True)
    config.configure_logging()
    assert exporter_log.propagate is False
    assert exporter_log.handlers == [attached]

    monkeypatch.setattr(exporter_log, "handlers", [])
    monkeypatch.setattr(exporter_log, "propagate", True)
    config.configure_logging()
    config.configure_logging()
    assert exporter_log.propagate is False
    assert len(exporter_log.handlers) == 1


def test_path_setting_keeps_configured_paths(qs, monkeypatch):
    monkeypatch.setattr(config, "LOCAL", True)
    monkeypatch.setenv("X_PATH", "/mnt/share/data")
    assert config.path_setting("X_PATH", "/data") == "/mnt/share/data"
    monkeypatch.setenv("X_PATH", "C:\\data")
    assert config.path_setting("X_PATH", "/data") == "C:\\data"
    monkeypatch.delenv("X_PATH")
    assert config.path_setting("X_PATH", "/data") == "./data"
    monkeypatch.setattr(config, "LOCAL", False)
    assert config.path_setting("X_PATH", "/data") == "/data"


async def test_health_reports_failed_index(client, qs, paths, seeded_bank):
    # A persist dir with a corrupt docstore.json is "expected" but fails to load.
    bad = paths.index_storage / seeded_bank
    bad.mkdir(parents=True)
    (bad / "docstore.json").write_text("not json", encoding="utf-8")
    await current_state().indexes.load_all()
    body = await (await client.get("/health")).get_json()
    assert body["status"] == "error"
    assert list(body["failed"]) == [seeded_bank]
    assert body["message"].startswith("Klarte ikke å laste indeks(er): ")


# ── /indexes ──────────────────────────────────────────────────────────────────

async def test_indexes_without_store(client):
    resp = await client.get("/indexes")
    assert resp.status_code == 200
    assert await resp.get_json() == []


async def test_indexes_lists_store_keys_sorted(client, paths):
    write_store(paths, {"b_bank": [], "a_bank": [{"url": "https://x"}]})
    assert await (await client.get("/indexes")).get_json() == ["a_bank", "b_bank"]


async def test_indexes_swallows_corrupt_store(client, paths):
    paths.document_store.write_text("{broken", encoding="utf-8")
    resp = await client.get("/indexes")
    assert resp.status_code == 200
    assert await resp.get_json() == []


# ── /query-types ──────────────────────────────────────────────────────────────

async def test_query_types_builtins(client):
    from aggregate_workflow import QUERY_TYPES
    body = await (await client.get("/query-types")).get_json()
    # Quart's JSON provider sorts keys, so catalogue order does not survive.
    assert list(body) == sorted(QUERY_TYPES)
    for key, cfg in body.items():
        for field in ("extract_system", "extract_prompt", "aggregate_system", "aggregate_prompt", "output_key"):
            assert field in cfg, (key, field)


async def test_query_types_include_custom(client, qs, paths):
    custom = {"min_mal": {"label": "Min mal", "extract_system": "x", "aggregate_system": "y"},
              # A stored key shadowing a built-in is ignored.
              "free": {"label": "Skygge"}}
    (paths.settings_dir / "custom_query_types.json").write_text(json.dumps(custom), encoding="utf-8")
    body = await (await client.get("/query-types")).get_json()
    assert set(body) == set(aggregate_workflow.QUERY_TYPES) | {"min_mal"}
    assert body["min_mal"]["custom"] is True
    assert body["min_mal"]["output_key"] == "findings"
    assert body["min_mal"]["default_question"] == ""
    assert body["free"].get("label") != "Skygge"


# ── /skills, /bank-labels ─────────────────────────────────────────────────────

async def test_skills_public_list_filters_by_bank_and_shows_instructions(client, paths):
    # Since cd80c83 the list carries each skill's prompt and the fixed server text,
    # so the search view can show the user what the model is told.
    from server.skills.service import DEFAULT_SKILL_TOP_K, SKILL_DIALOG_NOTE, SKILL_GROUNDING
    skills = {
        "b": {"label": "Bravo", "description": "d", "prompt": "P", "banks": [BANK], "dialog": True},
        "a": {"label": "alfa", "prompt": "P", "banks": [BANK], "top_k": 4},
        "c": {"label": "Charlie", "prompt": "P", "banks": ["other"]},
    }
    (paths.settings_dir / "skills.json").write_text(json.dumps(skills), encoding="utf-8")
    body = await (await client.get(f"/skills?index_name={BANK}")).get_json()
    assert body == [
        {"key": "a", "label": "alfa", "description": "", "dialog": False, "top_k": 4,
         "prompt": "P", "fixed": SKILL_GROUNDING.strip()},
        {"key": "b", "label": "Bravo", "description": "d", "dialog": True,
         "top_k": DEFAULT_SKILL_TOP_K, "prompt": "P",
         "fixed": (SKILL_GROUNDING + SKILL_DIALOG_NOTE).strip()},
    ]
    assert await (await client.get("/skills")).get_json() == []


async def test_bank_labels_empty_and_stored(client, paths):
    assert await (await client.get("/bank-labels")).get_json() == {}
    (paths.settings_dir / "bank_labels.json").write_text(json.dumps({BANK: "Min bank"}), encoding="utf-8")
    assert await (await client.get("/bank-labels")).get_json() == {BANK: "Min bank"}


# ── /document-store/filter-options ────────────────────────────────────────────

async def test_filter_options_missing_store_is_404(client, qs):
    resp = await client.get(f"/document-store/filter-options?index_name={BANK}")
    assert resp.status_code == 404
    error = (await resp.get_json())["error"]
    assert error == "Fant ikke dokumentlisten." and config.DOCUMENT_STORE_PATH not in error


async def test_filter_options_for_bank(client, seeded_bank):
    resp = await client.get(f"/document-store/filter-options?index_name={seeded_bank}")
    assert resp.status_code == 200
    body = await resp.get_json()
    assert body["publisert_av"] == ["FHI", "NIFU"]
    assert body["segment"] == ["Ernæring", "Fritid"]
    assert body["type_kilde"] == ["Rapport", "Undersøkelse"]
    assert body["tittel"] == sorted(d["tittel"] for d in DOCS)
    assert "dokumentkategori" not in body  # empty values are left out
    assert len(body["_entries"]) == 2
    assert body["_entries"][0]["filnavn"] == f"data/{seeded_bank}/{DOCS[0]['file']}"


async def test_filter_options_unknown_bank_is_empty_not_fallback(client, seeded_bank):
    body = await (await client.get("/document-store/filter-options?index_name=nope")).get_json()
    assert body == {"_entries": []}


async def test_filter_options_splits_semicolons_and_flattens_without_bank(client, paths):
    write_store(paths, {
        "a": [{"segment": "X; Y", "publisert_av": "P"}],
        "b": [{"segment": "Z", "text": "dropped"}],
    })
    body = await (await client.get("/document-store/filter-options")).get_json()
    assert body["segment"] == ["X", "Y", "Z"]
    assert body["_entries"] == [{"segment": "X; Y", "publisert_av": "P"}, {"segment": "Z"}]


# ── /me and /history ──────────────────────────────────────────────────────────

USER = "ola@example.org"


async def test_me_anonymous_and_by_header(client):
    assert await (await client.get("/me")).get_json() == {"user": None}
    body = await (await client.get("/me", headers={"X-MS-CLIENT-PRINCIPAL-NAME": USER})).get_json()
    assert body == {"user": USER}


async def test_me_from_principal_claims(client):
    principal = base64.b64encode(json.dumps(
        {"claims": [{"typ": "preferred_username", "val": USER}]}).encode()).decode()
    body = await (await client.get("/me", headers={"X-MS-CLIENT-PRINCIPAL": principal})).get_json()
    assert body == {"user": USER}


async def test_history_anonymous(client):
    assert await (await client.get("/history")).get_json() == {"history": [], "user": None}
    resp = await client.put("/history", json={"history": [{"q": 1}]})
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": False, "user": None, "stored": False}


async def test_history_roundtrip(client, qs, paths):
    h = {"X-MS-CLIENT-PRINCIPAL-NAME": USER}
    assert await (await client.get("/history", headers=h)).get_json() == {"history": [], "user": USER}

    items = [{"question": f"q{i}", "answer": "a"} for i in range(60)]
    resp = await client.put("/history", json={"history": items}, headers=h)
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": True, "user": USER, "stored": True, "count": 50}

    body = await (await client.get("/history", headers=h)).get_json()
    assert body["user"] == USER
    assert body["history"] == items[:50]
    # Stored as one file per user under INDEX_STORAGE/_user_history.
    assert (paths.index_storage / "_user_history" / f"{USER}.json").is_file()


async def test_history_put_accepts_bare_list_and_rejects_other(client):
    h = {"X-MS-CLIENT-PRINCIPAL-NAME": USER}
    resp = await client.put("/history", json=[{"q": 1}], headers=h)
    assert (await resp.get_json())["count"] == 1
    resp = await client.put("/history", json={"history": "nope"}, headers=h)
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Expected a JSON list or {history: [...]}"}


@pytest.mark.xfail(strict=True, reason="audit H1, deferred by owner decision: identity comes from a client-supplied header, so any "
                          "caller can read another user's history (IDOR)")
async def test_history_cannot_be_read_with_spoofed_identity_header(client):
    victim = {"X-MS-CLIENT-PRINCIPAL-NAME": "victim@example.org"}
    await client.put("/history", json=[{"question": "hemmelig"}], headers=victim)
    # A request that merely claims to be the victim, with no trusted auth.
    body = await (await client.get("/history", headers=victim)).get_json()
    assert body["history"] == []


# ── /index/info (unused by the client) ────────────────────────────────────────

async def test_index_info(client, qs, built_bank):
    body = await (await client.get("/index/info")).get_json()
    assert body["indexes"][built_bank]["document_chunks"] >= 2
    assert "storage" not in body  # no server paths in responses (audit M5)
    assert body["filterable_fields"] == sorted(FILTERABLE_FIELDS)


async def test_index_info_before_load_is_503(client):
    resp = await client.get("/index/info")
    assert resp.status_code == 503


# ── CORS ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("origin", ["http://localhost:5173", "https://witty-beach-06ba13e03.7.azurestaticapps.net"])
async def test_cors_exposes_content_disposition(client, qs, origin):
    """The client reads report download file names from Content-Disposition."""
    resp = await client.get("/health", headers={"Origin": origin})
    assert resp.headers.get("Access-Control-Allow-Origin") == origin
    exposed = [h.strip().lower() for h in resp.headers.get("Access-Control-Expose-Headers", "").split(",")]
    assert "content-disposition" in exposed
