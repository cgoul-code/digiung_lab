#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fyll en lokal utviklingsserver med to små testbanker, gjennom HTTP-API-et.

Start serveren først (scripts/dev_server.sh start), så:

    .venv/bin/python scripts/dev_seed.py                       # mot http://127.0.0.1:8000
    .venv/bin/python scripts/dev_seed.py --server http://127.0.0.1:8001

Alt går via de samme endepunktene som admin-klienten bruker: opprett bank,
legg til oppføringer (URL-er og en PDF hentet via /admin/fetch-url), lag en
skill, sett visningsnavn og eksempelspørsmål, og bygg banken med
/admin/reindex til den melder «done». Skriptet kan kjøres på nytt: det som
finnes fra før hoppes over, og byggingen er inkrementell.

Bankene er bevisst små (offentlige sider fra ung.no, helsenorge.no og fhi.no),
så embeddings koster nesten ingenting. Byggingen bruker bare
embedding-modellen; LLM-en brukes først når man spør eller analyserer.
"""
import argparse
import sys
import time

import requests

DEFAULT_SERVER = "http://127.0.0.1:8000"
HTTP_TIMEOUT = 120
BUILD_TIMEOUT = 900

SKILL_KEY = "dev_spor_dokumentene"
SKILL = {
    "key": SKILL_KEY,
    "label": "Spør dokumentene",
    "description": "Svarer kort på et spørsmål ut fra utdragene i dokumentbanken.",
    "prompt": (
        "Du svarer på spørsmål om ungdom og psykisk helse ut fra utdrag fra "
        "offentlige norske kilder. Svar kort og konkret, og vis til utdragene "
        "med [n]."
    ),
    "top_k": 6,
}

BANKS = {
    "dev_ung_psykisk": {
        "label": "Dev: Ung psykisk helse",
        "query_types": ["problems", "moments", "personas", "free"],
        "examples": [
            "Hva kan unge gjøre når de sliter med å sove?",
            "Hvilke råd gis til unge som føler seg utenfor?",
            "Hva er BUP, og hvordan får man hjelp der?",
        ],
        "urls": [
            {"url": "https://www.ung.no/psykisk/3444_Enkle_råd_når_livet_er_vanskelig.html",
             "tittel": "Enkle råd når livet er vanskelig", "publisert_av": "ung.no"},
            {"url": "https://www.ung.no/helsa-di/1785_Råd_til_deg_som_strever_med_å_sove.html",
             "tittel": "Søvn og søvnvansker", "publisert_av": "ung.no"},
            {"url": "https://www.ung.no/rad-nar-du-foler-deg-utenfor",
             "tittel": "Råd når du føler deg utenfor", "publisert_av": "ung.no"},
            {"url": "https://www.ung.no/psykisk/3222_Hva_er_BUP.html",
             "tittel": "Hva er BUP?", "publisert_av": "ung.no"},
            {"url": "https://www.helsenorge.no/psykisk-helse/ensomhet/",
             "tittel": "Ensomhet", "publisert_av": "Helsenorge"},
        ],
        "pdfs": [],
    },
    "dev_fhi_rapport": {
        "label": "Dev: FHI om barn og unge",
        "query_types": ["problems", "free"],
        "examples": [
            "Hvor vanlig er psykiske plager blant barn og unge?",
            "Hva sier FHI om utviklingen i psykiske plager over tid?",
        ],
        "urls": [
            {"url": "https://www.fhi.no/he/fr/folkehelserapporten/psykisk-helse/psykisk-helse-hos-barn-og-unge/",
             "tittel": "Psykiske plager og lidelser hos barn og unge", "publisert_av": "FHI",
             "type_kilde": "folkehelserapport"},
        ],
        # Hentes gjennom serverens egen /admin/fetch-url (net_guard) og lastes
        # opp som fil, slik admin-klienten gjør med en innlimt PDF-lenke.
        "pdfs": [
            {"url": "https://www.fhi.no/globalassets/dokumenterfiler/rapporter/2018/psykisk_helse_i_norge2018.pdf",
             "tittel": "Psykisk helse i Norge (2018)", "publisert_av": "FHI",
             "publisert_arstall": "2018", "type_kilde": "rapport"},
        ],
    },
}


class Api:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, method, path, **kw):
        kw.setdefault("timeout", HTTP_TIMEOUT)
        return requests.request(method, self.base + path, **kw)


def log(msg):
    print(msg, flush=True)


def check(res, what, ok_codes=(200,)):
    if res.status_code not in ok_codes:
        sys.exit(f"FEIL: {what}: HTTP {res.status_code} {res.text[:300]}")
    return res.json() if res.content else {}


def wait_for_server(api, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if api.call("GET", "/health", timeout=5).ok:
                return
        except requests.ConnectionError:
            pass
        time.sleep(1)
    sys.exit(f"FEIL: ingen server på {api.base} (start den med scripts/dev_server.sh start)")


def ensure_bank(api, name, spec):
    existing = check(api.call("GET", "/indexes"), "GET /indexes")
    if name in existing:
        log(f"  bank finnes: {name}")
    else:
        check(api.call("POST", "/admin/indexes",
                       json={"name": name, "query_types": spec["query_types"]}),
              f"opprett {name}")
        log(f"  opprettet bank: {name}")
    check(api.call("PUT", f"/admin/bank-labels/{name}", json={"label": spec["label"]}),
          "sett visningsnavn")
    check(api.call("PUT", f"/admin/example-questions/{name}", json={"questions": spec["examples"]}),
          "sett eksempelspørsmål")


def existing_keys(api, name):
    data = check(api.call("GET", "/admin/entries", params={"index_name": name}), "list oppføringer")
    keys = set()
    for e in data.get("entries", []):
        if e.get("url"):
            keys.add(e["url"])
        if e.get("kilde_url"):
            keys.add(e["kilde_url"])
    return keys


def add_entries(api, name, spec):
    have = existing_keys(api, name)
    for entry in spec["urls"]:
        if entry["url"] in have:
            continue
        body = {"segment": "dev", "malgruppe": "ungdom", "type_kilde": "nettside",
                "method": "GET", **entry}
        check(api.call("POST", "/admin/entries", params={"index_name": name}, json=body),
              f"legg til {entry['url']}", ok_codes=(200, 201))
        log(f"  + URL {entry['url']}")
    for pdf in spec["pdfs"]:
        if pdf["url"] in have:
            continue
        t0 = time.time()
        res = api.call("GET", "/admin/fetch-url", params={"url": pdf["url"]}, timeout=300)
        if not res.ok:
            sys.exit(f"FEIL: /admin/fetch-url {pdf['url']}: HTTP {res.status_code} {res.text[:300]}")
        fname = pdf["url"].rsplit("/", 1)[-1]
        form = {"segment": "dev", "malgruppe": "barn og unge", "kilde_url": pdf["url"],
                "kilde_type": "pdf", **{k: v for k, v in pdf.items() if k != "url"}}
        check(api.call("POST", "/admin/entries", params={"index_name": name},
                       files={"file": (fname, res.content, "application/pdf")}, data=form),
              f"last opp {fname}", ok_codes=(200, 201))
        log(f"  + PDF {fname} ({len(res.content) // 1024} KB, hentet på {time.time() - t0:.1f}s)")


def ensure_skill(api, banks):
    skills = check(api.call("GET", "/admin/skills"), "list skills").get("skills", [])
    if not any(s.get("key") == SKILL_KEY for s in skills):
        check(api.call("POST", "/admin/skills", json={**SKILL, "banks": banks}), "opprett skill")
        log(f"  opprettet skill: {SKILL_KEY}")
    else:
        check(api.call("PUT", f"/admin/skills/{SKILL_KEY}", json={"banks": banks}), "oppdater skill")
        log(f"  skill finnes: {SKILL_KEY}")


def build(api, name, mode="incremental"):
    t0 = time.time()
    res = api.call("POST", "/admin/reindex", params={"index_name": name, "mode": mode})
    job_id = check(res, f"start bygging av {name}")["job_id"]
    last, deadline = 0, time.time() + BUILD_TIMEOUT
    while time.time() < deadline:
        time.sleep(2)
        poll = api.call("GET", f"/admin/reindex/{job_id}", params={"last": last})
        if not poll.ok:
            continue
        data = poll.json()
        for ev in data.get("events", []):
            kind = ev.get("event")
            if kind in ("error", "file_error", "pruned", "reload", "reload_failed"):
                log(f"    {kind}: {ev.get('tittel') or ev.get('message') or ''}")
        last = data.get("total", last)
        # Ingest's own "done" event comes before the new index is loaded;
        # the job's status changes only after the reload.
        if data.get("status") == "error":
            sys.exit(f"FEIL: byggingen av {name} feilet")
        if data.get("status") == "done":
            log(f"  bygget {name} på {time.time() - t0:.0f}s")
            return
    sys.exit(f"FEIL: byggingen av {name} tok mer enn {BUILD_TIMEOUT}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--full", action="store_true", help="full ombygging i stedet for inkrementell")
    args = p.parse_args()

    api = Api(args.server)
    wait_for_server(api)
    for name, spec in BANKS.items():
        log(f"[{name}]")
        ensure_bank(api, name, spec)
        add_entries(api, name, spec)
    ensure_skill(api, sorted(BANKS))
    for name in BANKS:
        build(api, name, "full" if args.full else "incremental")

    health = check(api.call("GET", "/health"), "GET /health")
    log(f"/health: ready={health.get('ready')} loaded={health.get('loaded')}")
    if not health.get("ready"):
        sys.exit("FEIL: serveren er ikke klar etter byggingen")


if __name__ == "__main__":
    main()
