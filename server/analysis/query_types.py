"""Analysetyper (query types): the built-in QUERY_TYPES with their stored
prompt overrides, plus the custom types made at runtime."""
import re

from aggregate_workflow import QUERY_TYPES
from server import state
from server.analysis.wizard import check_aggregate_prompt
from server.storage import settings

EDITABLE_PROMPT_FIELDS = ("extract_system", "extract_prompt", "aggregate_system", "aggregate_prompt")

CUSTOM_QT_TEXT_FIELDS = (
    "label", "description", "default_question",
    "extract_system", "extract_prompt", "aggregate_system", "aggregate_prompt",
)


# Without these the analysis has no instruction to run; the rest can be blank.
CUSTOM_QT_REQUIRED = ("label", "extract_system", "aggregate_system")


# Set by the wizard, not typed by hand: the shape of the JSON a structured
# template asks for, plus the answers it was built from so it can be reopened.
CUSTOM_QT_SPEC_FIELDS = (
    "structured", "doc_fields", "doc_notes",
    "agg_items_key", "agg_items_label", "agg_item_fields", "agg_top_fields", "wizard",
)


SUGGEST_QT_SYSTEM = (
    "Du hjelper til med å sette opp en ny analysemal for et verktøy som leser "
    "mange dokumenter og oppsummerer funn på tvers.\n\n"
    "Analysen skjer i to steg, og du skal skrive systeminstruksjonen for begge:\n"
    "1) «extract_system» — leser ETT dokument om gangen og trekker ut det som er "
    "relevant. Den skal be om en punktliste på norsk, ett konkret funn per punkt, "
    "og avslutte med: Hvis dokumentet ikke er relevant, svar: INGEN RELEVANTE FUNN.\n"
    "2) «aggregate_system» — får punktlistene fra alle dokumentene og slår dem "
    "sammen. Den MÅ kreve svar i nøyaktig dette formatet, med doble klammer:\n"
    '{{"items": [{{"label": "Kort navn", "description": "1-2 setninger", '
    '"sources": ["Dokumenttittel"]}}]}}\n\n'
    "Skriv instruksjonene på norsk, i imperativ, rettet mot modellen. Hold hver "
    "på 3-6 linjer. Ikke bruk andre klammeparenteser enn de i formatet over.\n\n"
    "Svar KUN med JSON:\n"
    '{{"extract_system": "...", "aggregate_system": "...", "default_question": "..."}}\n'
    "der default_question er et naturlig spørsmål malen kan kjøres med."
)


def suggest_query_type(label: str, description: str) -> dict:
    from langchain_core.messages import SystemMessage, HumanMessage
    from aggregate_workflow import _parse_json_block

    prompt = (
        f"Navn på analysemalen: {label}\n"
        f"Beskrivelse av hva den skal finne: {description}\n\n"
        "Returner JSON-objektet med instruksjonene."
    )
    response = state.current().llm.extract.invoke([
        SystemMessage(content=SUGGEST_QT_SYSTEM),
        HumanMessage(content=prompt),
    ])
    parsed = _parse_json_block(response.content or "") or {}
    out = {}
    for k in ("extract_system", "aggregate_system", "default_question"):
        v = parsed.get(k)
        out[k] = v.strip() if isinstance(v, str) else ""
    if not out["extract_system"] or not out["aggregate_system"]:
        raise ValueError("Modellen returnerte ikke begge instruksjonene.")
    # The model is told to double its braces; make sure it actually did before
    # this text becomes a template someone runs.
    check_aggregate_prompt(out["aggregate_system"])
    return out


def query_type_locked(qt: str) -> str:
    """Why this analysemal can't be changed — empty when it can.

    Compiled templates are part of the product. A custom one moved to «innebygd»
    is part of the standard set the same way; moving it back is the way in.
    """
    if qt in QUERY_TYPES:
        return "Innebygde analysemaler kan ikke redigeres eller slettes."
    cfg = (settings.custom_query_types.load() or {}).get(qt)
    if isinstance(cfg, dict) and cfg.get("builtin"):
        return ("Malen er flyttet til de innebygde. Gjør den om til egen mal "
                "igjen for å endre eller slette den.")
    return ""


def safe_qt_key(key: str) -> str:
    if not key or not re.fullmatch(r"[a-z0-9_]{2,40}", key):
        raise ValueError(
            f"Ugyldig nøkkel: {key!r}. Bruk 2-40 tegn: små bokstaver, tall og understrek."
        )
    if key in QUERY_TYPES:
        raise ValueError(f"«{key}» er en innebygd analysetype og kan ikke overskrives.")
    return key


def clean_query_type_keys(keys) -> list:
    """Keep only known query-type keys, de-duplicated and in catalogue order.

    Custom types count as known — a bank pinned to one at creation time would
    otherwise silently lose it and fall back to the defaults."""
    if not isinstance(keys, list):
        return []
    wanted = {k for k in keys if isinstance(k, str)}
    return [qt for qt in effective_query_types() if qt in wanted]


def effective_query_types() -> dict:
    """Built-in QUERY_TYPES with persisted overrides applied to the editable fields."""
    overrides = settings.prompt_overrides.load()
    effective = {}
    for qt, cfg in QUERY_TYPES.items():
        merged = dict(cfg)
        ov = overrides.get(qt) or {}
        for field in EDITABLE_PROMPT_FIELDS:
            v = ov.get(field)
            if isinstance(v, str) and v.strip():
                merged[field] = v
        effective[qt] = merged

    # Custom types last, and never over a built-in: a stored key that shadowed
    # one would silently change an analysis people rely on.
    for qt, cfg in (settings.custom_query_types.load() or {}).items():
        if qt in effective or not isinstance(cfg, dict):
            continue
        merged = dict(cfg)
        # One key for every custom type, structured or not — what the items hold
        # is declared in the type's own fields, not signalled by where they sit.
        merged["output_key"] = "findings"
        merged["custom"] = True
        merged.setdefault("default_question", "")
        effective[qt] = merged
    return effective


def effective_cfg(query_type: str) -> dict:
    eff = effective_query_types()
    return eff.get(query_type) or eff.get("free")
