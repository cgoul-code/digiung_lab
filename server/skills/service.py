"""Skills.

A skill is written as a Markdown file: optional front matter for its name,
description and how many passages it reads, and the prompt as the body. The
file is the unit people pass around, so it imports and exports whole.
"""
import re
from typing import Optional

MAX_SKILL_PROMPT_LEN = 30000
DEFAULT_SKILL_TOP_K = 10
MAX_SKILL_TOP_K = 100


def parse_skill_markdown(text: str) -> dict:
    """A skill file → {label, description, top_k, prompt}.

    Front matter is simple `key: value` lines between two `---` lines; `name`
    and `label` both name the skill. Without front matter the first `# heading`
    names it and the whole file is the prompt."""
    text = (text or "").replace("\r\n", "\n").lstrip("﻿")
    meta, body = {}, text
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if m:
        body = m.group(2)
        for line in m.group(1).split("\n"):
            k, sep, v = line.partition(":")
            if sep:
                meta[k.strip().lower()] = v.strip().strip('"\'')
    out = {"prompt": body.strip()}
    label = meta.get("label") or meta.get("name") or ""
    if not label:
        h = re.search(r"^#\s+(.+)$", body, re.M)
        label = h.group(1).strip() if h else ""
    out["label"] = label
    out["description"] = meta.get("description", "")
    if meta.get("top_k"):
        out["top_k"] = meta["top_k"]
    if meta.get("dialog"):
        out["dialog"] = meta["dialog"]
    return out


def as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "ja", "yes", "1", "on")
    return bool(v)


def clean_skill(raw: dict, existing: Optional[dict] = None) -> dict:
    """Validate a skill's fields, on top of what it already holds."""
    skill = dict(existing or {})
    for f in ("label", "description", "prompt"):
        if f in raw:
            v = raw.get(f)
            if not isinstance(v, str):
                raise ValueError(f"«{f}» må være tekst.")
            skill[f] = v.strip()
    if "top_k" in raw:
        try:
            top_k = int(raw.get("top_k"))
        except (TypeError, ValueError):
            raise ValueError("Antall tekstbiter må være et tall.")
        skill["top_k"] = max(1, min(MAX_SKILL_TOP_K, top_k))
    skill.setdefault("top_k", DEFAULT_SKILL_TOP_K)
    # A dialogbasert skill always runs as a samtale and may ask the user back.
    if "dialog" in raw:
        skill["dialog"] = as_bool(raw.get("dialog"))
    skill.setdefault("dialog", False)
    if "banks" in raw:
        banks = raw.get("banks")
        if not isinstance(banks, list):
            raise ValueError("«banks» må være en liste.")
        skill["banks"] = sorted({b for b in banks if isinstance(b, str) and b})
    skill.setdefault("banks", [])
    skill.setdefault("description", "")

    if not skill.get("label"):
        raise ValueError("Skillen mangler et navn.")
    if not skill.get("prompt"):
        raise ValueError("Skillen mangler en prompt.")
    if len(skill["prompt"]) > MAX_SKILL_PROMPT_LEN:
        raise ValueError(f"Prompten kan være høyst {MAX_SKILL_PROMPT_LEN} tegn.")
    return skill


def skill_key_from(label: str, taken) -> str:
    """A key suggested from the name, the way the veiviser makes field keys."""
    base = (label or "").lower()
    for a, b in (("æ", "ae"), ("ø", "o"), ("å", "a")):
        base = base.replace(a, b)
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")[:36] or "skill"
    if len(base) < 2:
        base = "skill"
    key, n = base, 2
    while key in taken:
        key = f"{base}_{n}"
        n += 1
    return key


# Appended to every skill's own prompt: the passages are all it has seen, so it
# has to say where each claim comes from and say so when they fall short.
SKILL_GROUNDING = """

KILDEGRUNNLAG FOR DETTE SVARET
Du får utdrag fra dokumentbanken, nummerert [1], [2] osv. De er det eneste kunnskapsgrunnlaget du har tilgang til i dette svaret.
- Bygg svaret på utdragene. Vis til kilden med nummeret i hakeparentes, f.eks. [2], rett etter det den støtter.
- Ikke oppgi titler, sidetall, lenker eller sitater som ikke står i utdragene. Lenker til kildene legges på automatisk.
- Hvis utdragene ikke er nok til å svare, eller bare dekker deler av spørsmålet, si det tydelig.

FORM PÅ SVARET
Skriv i Markdown, og gjør svaret lett å lese på et blikk:
- Start med et kort, direkte svar på én til to setninger, uten overskrift over.
- Sammenligner du to eller flere ting, bruk en Markdown-tabell: én kolonne per ting, én rad per forhold, korte celler. Kildehenvisningene [n] står i cellene.
- Ellers: korte avsnitt. Bruk punktlister bare for reelle oppramsinger, og ikke underpunkter.
- Bruk få overskrifter (##), og bare når svaret har flere tydelige deler. Ikke nummerer overskriftene.
- Bruk fet skrift sparsomt, ikke på navn og begreper som går igjen.
- Hold svaret kort: ta med det som besvarer spørsmålet, ikke alt utdragene inneholder.

HTML-SIDE
Bare når brukeren uttrykkelig ber om en HTML-side, en nettside, et dashbord, en interaktiv oversikt eller lignende, gjelder dette i stedet for formreglene over:
- Lever ett komplett, selvstendig HTML-dokument i én kodeblokk som starter med ```html og slutter med ```.
- Legg all CSS og JavaScript inn i dokumentet. Ikke bruk eksterne ressurser: ingen CDN-er, skrifter, bilder eller kall til nettet — siden vises uten nettilgang.
- Gjør siden lesbar på både smal og bred skjerm, og behold kildehenvisningene [n] i teksten.
- Skriv høyst én kort setning utenfor kodeblokken."""


# Appended in samtalemodus: earlier answers cited passages the model no longer sees.
SKILL_CHAT_NOTE = """

SAMTALE
Dette er en samtale. De tidligere spørsmålene og svarene er med som sammenheng, slik at du kan forstå oppfølgingsspørsmål.
- Utdragene i siste melding er hentet på nytt for det siste spørsmålet. Henvis bare til dem med [n].
- Ikke gjenta tidligere svar; svar på det som spørres om nå, og bygg videre på samtalen der det passer."""


# Appended for a dialogbasert skill, from the first turn on.
SKILL_DIALOG_NOTE = """

DIALOG
Du fører en dialog med brukeren, og kan stille spørsmål tilbake.
- Hvis spørsmålet er uklart, for vidt, eller kan forstås på flere måter som ville gitt ulike svar: still ett til tre korte, konkrete oppklarende spørsmål i stedet for å gjette. Gi da ikke et fullt svar i samme melding.
- Hvis et godt svar avhenger av opplysninger bare brukeren har (f.eks. hvem det gjelder, alder, rolle, tidsrom, hvilken løsning eller situasjon), og de ikke er oppgitt: spør etter akkurat de opplysningene før du svarer. Er det bare en mindre del som avhenger av dem, svar på resten og spør om det som mangler til slutt.
- Er spørsmålet klart nok, svar direkte. Ikke spør om noe som allerede fremgår av samtalen, og ikke spør mer enn nødvendig.
- Når brukeren svarer på et spørsmål du har stilt, bruk svaret sammen med det opprinnelige spørsmålet og svar på saken.
- Hvis søket ikke ga noen utdrag, si det kort og spør hva brukeren er ute etter, eller foreslå hvordan spørsmålet kan presiseres.
- Etter et svar kan du, når det er naturlig, avslutte med ett kort forslag til hva brukeren kan spørre videre om."""


SKILL_CONDENSE_PROMPT = """Du gjør om et oppfølgingsspørsmål i en samtale til ett selvstendig søk i en dokumentbank.
Skriv spørsmålet om slik at det kan forstås uten samtalen: sett inn hva «det», «dette», «de» osv. viser til.
Hvis den siste meldingen er et svar på et oppklarende spørsmål fra assistenten, lag søket av det opprinnelige spørsmålet presisert med svaret.
Hvis spørsmålet allerede står på egne ben, skriv det uendret.
Svar bare med søket, på samme språk som spørsmålet, uten forklaring."""


SKILL_HISTORY_TURNS = 6          # earlier turns sent to the model
SKILL_HISTORY_ANSWER_CHARS = 3000
SKILL_HISTORY_HTML_CHARS = 60000


# One or more [n] in a row, not directly after a name or bracket (that is indexing).
_HTML_CITE = re.compile(r"(?<![\w\])])\s*(?:\[\d+(?:\s*[,–-]\s*\d+)*\])+")


def skill_history(raw) -> list:
    """The earlier turns of a skill conversation, cleaned: the last few, cut to
    size, with their [n] markers removed — those pointed at passages from an
    earlier search, which would clash with the numbering of this one."""
    turns = []
    for t in (raw if isinstance(raw, list) else [])[-SKILL_HISTORY_TURNS:]:
        if not isinstance(t, dict):
            continue
        q = str(t.get("question") or "").strip()[:1000]
        a = str(t.get("answer") or "")
        if re.search(r"```html|<html[\s>]|<!doctype html", a, re.I):
            # An HTML page is kept whole, so "gjør tabellen smalere" has the page
            # to change. Its scripts are left alone, and so is anything that
            # reads as code (items[0]) rather than a citation.
            parts = re.split(r"(<script\b[\s\S]*?</script>)", a, flags=re.I)
            a = "".join(p if i % 2 else _HTML_CITE.sub("", p) for i, p in enumerate(parts))
            limit = SKILL_HISTORY_HTML_CHARS
        else:
            a = re.sub(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]", "", a)
            limit = SKILL_HISTORY_ANSWER_CHARS
        a = a.strip()
        if q and a:
            turns.append((q, a[:limit]))
    return turns
