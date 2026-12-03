"""Analysemal-veiviseren.

The wizard asks what the analysis should look for and what it should hand back;
the four prompts are written from those answers here, on the server, so the
preview the author approves is the text the analysis actually runs. Its own
answers are stored alongside (`wizard`), so the template can be reopened and
changed in the same terms it was written in — rather than by editing prose that
has to stay in step with a JSON example further down.

Shape is Strategisk risiko's: per document a JSON object with a list per
declared field, and across documents a list of items each carrying the same
fields, under `temaer`.
"""
import re


def check_aggregate_prompt(text: str) -> None:
    """aggregate_system is .format()-ed at run time, so every literal brace must
    be doubled. Catch it here rather than as a KeyError after the per-document
    pass has already run."""
    try:
        (text or "").format(n_personas=1)
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(
            "Instruksjonen for oppsummeringen inneholder klammeparenteser som ikke "
            f"kan tolkes ({e}). JSON-eksempler må ha doble klammer: "
            '{{"items": [...]}} i stedet for {"items": [...]}.'
        )


WIZARD_ITEMS_KEY = "temaer"
MAX_WIZARD_FIELDS = 12
MAX_WIZARD_RULES = 20


# How the synthesis merges findings, ticked in the wizard. The sentences live
# here so every template states a rule the same way, and the client shows them
# verbatim — what is ticked is what the model reads.
WIZARD_AGG_RULES = {
    "monstre":      "Identifiser mønstre som går igjen på tvers av dokumentene.",
    "sla_sammen":   "Slå sammen funn som overlapper eller beskriver det samme, i stedet for å gjenta dem.",
    "kilder":       "Oppgi for hvert funn hvilke dokumenter (titler) som peker i samme retning.",
    "flere_kilder": "Prioriter funn som støttes av flere dokumenter, og si tydelig fra når et funn bare bygger på ett.",
    "sorter":       "List de best underbygde funnene først.",
    "ikke_nytt":    "Ikke legg til funn som ikke finnes i analysene per dokument.",
}


# Not a sentence of its own: carries the concept definitions from the
# per-document step into the synthesis as well.
WIZARD_AGG_CONCEPTS = "begreper"


def _esc_braces(text: str) -> str:
    """aggregate_system goes through .format() before it is sent, so text written
    by an author has its braces doubled — a JSON example in an instruction is
    something to show the model, not a placeholder to substitute."""
    return (text or "").replace("{", "{{").replace("}", "}}")


def clean_spec_fields(raw, what: str, *, required=True) -> list[dict]:
    """Validate one list of author-defined JSON fields → [{key, label, ...}]."""
    if raw in (None, ""):
        raw = []
    if not isinstance(raw, list):
        raise ValueError(f"{what}: forventet en liste med felt.")
    out, seen = [], set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"{what}: hvert felt må være et objekt.")
        key = (entry.get("key") or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{2,40}", key):
            raise ValueError(
                f"{what}: ugyldig feltnøkkel {entry.get('key')!r}. "
                "Bruk 2-40 tegn: små bokstaver, tall og understrek."
            )
        if key in ("relevant", "label", "beskrivelse", "sources", WIZARD_ITEMS_KEY):
            raise ValueError(f"{what}: «{key}» er reservert og kan ikke brukes som feltnøkkel.")
        if key in seen:
            raise ValueError(f"{what}: feltnøkkelen «{key}» er brukt mer enn én gang.")
        seen.add(key)
        label = (entry.get("label") or "").strip()
        if not label:
            raise ValueError(f"{what}: feltet «{key}» mangler en overskrift.")
        field = {"key": key, "label": label}
        desc = (entry.get("beskrivelse") or entry.get("description") or "").strip()
        if desc:
            field["beskrivelse"] = desc
        if entry.get("lead"):
            field["lead"] = True
        if entry.get("context") is False:
            field["context"] = False
        # tone marks a field with a coloured margin stripe. Legacy value
        # "danger" (red) is still accepted; otherwise a #rrggbb colour.
        tone = (entry.get("tone") or "").strip()
        if tone:
            if tone != "danger" and not re.fullmatch(r"#[0-9a-fA-F]{6}", tone):
                raise ValueError(f"{what}: ugyldig strekfarge {tone!r} (bruk #rrggbb).")
            field["tone"] = tone
        out.append(field)
    if required and not out:
        raise ValueError(f"{what}: legg til minst ett felt.")
    if len(out) > MAX_WIZARD_FIELDS:
        raise ValueError(f"{what}: høyst {MAX_WIZARD_FIELDS} felt.")
    return out


def clean_wizard_spec(raw) -> dict:
    """Validate the wizard's answers → the spec the template is written from."""
    if not isinstance(raw, dict):
        raise ValueError("Veiviseren sendte ingen svar å bygge malen av.")

    spec = {
        "rolle":           (raw.get("rolle") or "").strip(),
        "oppdrag":         (raw.get("oppdrag") or "").strip(),
        "svarstil":        (raw.get("svarstil") or "").strip(),
        "irrelevant_regel": (raw.get("irrelevant_regel") or "").strip(),
        "agg_rolle":       (raw.get("agg_rolle") or "").strip(),
        # A spec from before the summary had parts kept all of it in one free
        # text. That text is the task now, and nothing is added around it.
        "agg_oppdrag":     (raw.get("agg_oppdrag") or raw.get("agg_instruksjon") or "").strip(),
        "agg_svarstil":    (raw.get("agg_svarstil") or "").strip(),
        # True: the synthesis answers in the same style as the documents.
        "agg_svarstil_lik": bool(raw.get("agg_svarstil_lik")),
    }
    if not spec["oppdrag"]:
        raise ValueError("Skriv hva analysen skal spørre hvert dokument om.")
    if not spec["agg_oppdrag"]:
        raise ValueError("Skriv hva oppsummeringen skal gjøre på tvers av dokumentene.")

    # Aggregation rules are author-editable free text: a list of {text, on}.
    # Older specs (and the built-in seeds) instead carry a list of keys in
    # `agg_regler`; map those to their canonical sentences so both shapes compose
    # identically. `agg_begreper` carries the concept definitions into the
    # synthesis (was the "begreper" key in agg_regler).
    raw_rules = raw.get("agg_rules")
    if raw_rules is None:
        regler = raw.get("agg_regler") or []
        if not isinstance(regler, list):
            raise ValueError("Reglene for oppsummeringen må være en liste.")
        chosen = set(regler)
        raw_rules = [{"text": WIZARD_AGG_RULES[k], "on": True}
                     for k in WIZARD_AGG_RULES if k in chosen]
        spec["agg_begreper"] = WIZARD_AGG_CONCEPTS in chosen
    else:
        spec["agg_begreper"] = bool(raw.get("agg_begreper"))
    if not isinstance(raw_rules, list):
        raise ValueError("Reglene for oppsummeringen må være en liste.")
    rules = []
    for entry in raw_rules:
        if not isinstance(entry, dict):
            raise ValueError("Hver regel må være et objekt med tekst.")
        text = (entry.get("text") or "").strip()
        if not text:
            continue
        if len(text) > 400:
            raise ValueError("En regel kan være høyst 400 tegn.")
        rules.append({"text": text, "on": entry.get("on", True) is not False})
    if len(rules) > MAX_WIZARD_RULES:
        raise ValueError(f"Høyst {MAX_WIZARD_RULES} regler for oppsummeringen.")
    spec["agg_rules"] = rules

    begreper = []
    for entry in (raw.get("begreper") or []):
        if not isinstance(entry, dict):
            continue
        term = (entry.get("term") or "").strip()
        definisjon = (entry.get("definisjon") or "").strip()
        if not term:
            continue
        if not definisjon:
            raise ValueError(f"Begrepet «{term}» mangler en definisjon.")
        begreper.append({"term": term, "definisjon": definisjon})
    if len(begreper) > MAX_WIZARD_FIELDS:
        raise ValueError(f"Høyst {MAX_WIZARD_FIELDS} sentrale begrep.")
    spec["begreper"] = begreper

    spec["doc_fields"] = clean_spec_fields(raw.get("doc_fields"), "Felt per dokument")
    spec["doc_notes"] = clean_spec_fields(raw.get("doc_notes"), "Vurderinger per dokument", required=False)
    spec["agg_item_fields"] = clean_spec_fields(raw.get("agg_item_fields"), "Felt per funn i oppsummeringen")
    spec["agg_top_fields"] = clean_spec_fields(raw.get("agg_top_fields"), "Felt på tvers i oppsummeringen", required=False)

    overlap = {f["key"] for f in spec["doc_fields"]} & {f["key"] for f in spec["doc_notes"]}
    if overlap:
        raise ValueError(
            f"«{sorted(overlap)[0]}» er både en liste og en vurdering per dokument — "
            "samme nøkkel kan bare brukes én gang i dokumentsvaret."
        )
    overlap = {f["key"] for f in spec["agg_item_fields"]} & {f["key"] for f in spec["agg_top_fields"]}
    if overlap:
        raise ValueError(
            f"«{sorted(overlap)[0]}» ligger både under det enkelte funnet og på tvers — "
            "samme nøkkel kan bare brukes én gang i oppsummeringen."
        )

    spec["item_label"] = (raw.get("item_label") or "").strip() or "Kort navn på funnet"
    spec["item_beskrivelse"] = (raw.get("item_beskrivelse") or "").strip() or "1-3 setninger"
    # What one entry in the synthesis is called, for «12 risikoområder» over the
    # result. Plural, lowercase.
    spec["items_label"] = (raw.get("items_label") or "").strip() or "funn"
    return spec


def _json_lines(fields: list[dict], *, list_valued: bool, indent: str) -> list[str]:
    """The declared fields written out as lines of a JSON example."""
    lines = []
    for f in fields:
        hint = f.get("beskrivelse") or f["label"].lower()
        value = f'["{hint}"]' if list_valued else f'"{hint}"'
        lines.append(f'{indent}"{f["key"]}": {value}')
    return lines


def _concepts_block(begreper: list[dict]) -> str:
    return (
        "Begrepsapparat du SKAL holde adskilt:\n"
        + "\n".join(f"- {b['term']}: {b['definisjon']}" for b in begreper)
    )


def compose_wizard_prompts(spec: dict) -> dict:
    """The spec written out as the four prompts the workflow runs."""
    # ── Per document ──
    parts = []
    if spec["rolle"]:
        parts.append(spec["rolle"])
    parts.append(spec["oppdrag"])
    if spec["begreper"]:
        parts.append(_concepts_block(spec["begreper"]))
    if spec["svarstil"]:
        parts.append(spec["svarstil"])

    body = ['  "relevant": true']
    body += _json_lines(spec["doc_notes"], list_valued=False, indent="  ")
    body += _json_lines(spec["doc_fields"], list_valued=True, indent="  ")
    irrelevant = spec["irrelevant_regel"] or "Hvis dokumentet ikke er relevant"
    parts.append(
        "Svar KUN med gyldig JSON i dette formatet (ingen tekst utenfor JSON):\n"
        "{\n" + ",\n".join(body) + "\n}\n"
        + f'{irrelevant}, svar: {{"relevant": false}}.'
    )
    extract_system = "\n\n".join(parts)

    # ── Across documents ──
    # Same order as per document: who, what, how to merge, concepts, style.
    agg_parts = []
    if spec.get("agg_rolle"):
        agg_parts.append(spec["agg_rolle"])
    agg_parts.append(spec["agg_oppdrag"])
    rules = [r["text"] for r in (spec.get("agg_rules") or []) if r.get("on") and r.get("text")]
    if rules:
        agg_parts.append("Slik slår du sammen funnene:\n" + "\n".join(f"- {r}" for r in rules))
    if spec.get("agg_begreper") and spec["begreper"]:
        agg_parts.append(_concepts_block(spec["begreper"]))
    agg_style = spec["svarstil"] if spec.get("agg_svarstil_lik") else spec.get("agg_svarstil")
    if agg_style:
        agg_parts.append(agg_style)

    # Everything an author wrote is shown to the model, never substituted into.
    item_lines = [
        f'      "label": "{spec["item_label"]}"',
        f'      "beskrivelse": "{spec["item_beskrivelse"]}"',
    ]
    item_lines += _json_lines(spec["agg_item_fields"], list_valued=True, indent="      ")
    item_lines.append('      "sources": ["Tittel1", "Tittel2"]')

    top_lines = _json_lines(spec["agg_top_fields"], list_valued=True, indent="  ")
    top_lines.append(
        f'  "{WIZARD_ITEMS_KEY}": [\n    {{\n' + ",\n".join(item_lines) + "\n    }\n  ]"
    )

    aggregate_system = (
        _esc_braces("\n\n".join(agg_parts))
        + "\n\nSvar KUN med gyldig JSON i dette formatet (ingen tekst utenfor JSON):\n"
        + _esc_braces("{\n" + ",\n".join(top_lines) + "\n}")
    )

    return {
        "extract_system": extract_system,
        "extract_prompt": (
            "Spørsmål/fokus: {question}\n\n"
            "Dokumenttittel: {tittel}\n{context}\n\n"
            "Analyser dette dokumentet og svar med JSON som beskrevet."
        ),
        "aggregate_system": aggregate_system,
        "aggregate_prompt": (
            "Spørsmål/fokus: {question}\n"
            "Analyser per dokument fra {n_docs} dokumenter:\n{all_findings}\n"
            "Lag en syntese på tvers som beskrevet."
        ),
    }


def wizard_config(spec: dict) -> dict:
    """The stored template: the composed prompts, the shape the renderers read,
    and the answers it was written from."""
    # The top field stands for the document where only one list fits, so the
    # order the author set is all it takes.
    doc_fields = [dict(f) for f in spec["doc_fields"]]
    return {
        **compose_wizard_prompts(spec),
        "structured":      True,
        "doc_fields":      doc_fields,
        "doc_notes":       [dict(f) for f in spec["doc_notes"]],
        "agg_items_key":   WIZARD_ITEMS_KEY,
        "agg_items_label": spec["items_label"],
        "agg_item_fields": [dict(f) for f in spec["agg_item_fields"]],
        "agg_top_fields":  [dict(f) for f in spec["agg_top_fields"]],
        "wizard":          spec,
    }
