"""Analysis reports: one block model, two renderers (.docx and .pdf).

The report is walked once into a flat list of heading/paragraph blocks, then
rendered to either format. Keeping the traversal in one place is what lets the
Word and PDF versions carry the same content.
"""
import datetime
import re
from io import BytesIO

from aggregate_workflow import _spec_fields


def _xml_safe(text) -> str:
    """Remove characters invalid in XML 1.0 (NULL bytes and control chars)."""
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', str(text or ''))


def _add_hyperlink(paragraph, url: str, text: str):
    """Append a clickable hyperlink run to a python-docx paragraph."""
    from docx.oxml.shared import OxmlElement, qn
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    r_pr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    r_pr.append(u)
    new_run.append(r_pr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def _source_labels(sources) -> str:
    """Render an aggregate item's 'sources' (dicts or strings) as 'Tittel (s. 1, 2)'."""
    labels = []
    for s in sources or []:
        if isinstance(s, dict):
            tittel = s.get("tittel") or ""
            pages = s.get("pages") or []
            labels.append(tittel + (f" (s. {', '.join(str(pg) for pg in pages)})" if pages else ""))
        else:
            labels.append(str(s))
    return "; ".join(_xml_safe(l) for l in labels)


def _norm_title(s: str) -> str:
    """Loose key for matching a finding's source back to the document it came
    from — the two are produced by different LLM passes, so spacing and casing
    can't be relied on."""
    return " ".join((s or "").split()).casefold()


def _chunks_for(entry, pages):
    """Passages from one document backing one finding. When the finding names
    pages, those win; otherwise everything the document contributed is shown,
    since narrowing further would be guesswork."""
    chunks = entry.get("chunks") or []
    if not pages:
        return chunks
    want = {str(p).strip() for p in pages if p not in (None, "")}
    hit = [c for c in chunks if str(c.get("page")).strip() in want]
    return hit or chunks


# A block is a heading or a paragraph built from styled runs. A run is a piece of
# text that may be bold, italic, or a hyperlink. Paragraph `style` is one of
# None, "bullet", "bullet2" (a nested bullet) or "quotehead".
def _run(text, *, b=False, i=False, href=None):
    return {"s": _xml_safe(text), "b": b, "i": i, "href": (href or "").strip() or None}


def _h(level, text=None, runs=None):
    return {"t": "heading", "level": level, "runs": runs if runs is not None else [_run(text or "")]}


def _p(runs=None, *, text=None, style=None, b=False, i=False):
    if runs is None:
        runs = [_run(text or "", b=b, i=i)]
    return {"t": "para", "style": style, "runs": runs}


def _report_blocks(result: dict, cfg: dict) -> list:
    """Walk one analysis result into heading/paragraph blocks — the single source
    of truth that both the .docx and .pdf renderers consume. `cfg` is the
    effective configuration of the result's query type."""
    OUTPUT_KEYS = {
        "problems": "problems", "moments": "moments", "personas": "personas",
        "free": "findings", "strategisk_risiko": "risikoomrader",
    }
    qt      = result.get("query_type", "")
    idx     = result.get("index_name", "")
    items   = result.get(OUTPUT_KEYS.get(qt, "findings"), [])
    per_doc = result.get("per_doc_findings", [])

    blocks: list = []
    add = blocks.append

    def doc_heading(entry, level):
        parts = [(entry.get("tittel") or entry.get("filename") or "").strip()]
        if (entry.get("publisert_av") or "").strip():
            parts.append(entry["publisert_av"].strip())
        if entry.get("publisert_arstall") not in (None, ""):
            parts.append(str(entry["publisert_arstall"]))
        label = " - ".join(p for p in parts if p)
        add(_h(level, runs=[_run(label, href=entry.get("kilde_url"))]))

    def add_bullets(label, values, style="bullet"):
        values = [v for v in (values or []) if str(v).strip()]
        if not values:
            return
        if label:
            add(_p(text=label, b=True))
        for v in values:
            add(_p(text=str(v), style=style))

    def add_quotes(chunks):
        for chunk in chunks or []:
            excerpt = (chunk.get("excerpt") or "").strip()
            if not excerpt:
                continue
            runs = []
            page = chunk.get("page")
            if page is not None:
                runs.append(_run(f"[Side {page}] ", b=True))
            runs.append(_run(f"«{excerpt}»", i=True))
            deep = (chunk.get("deep_link") or "").strip()
            if deep:
                runs.append(_run("  "))
                runs.append(_run("↗ åpne sitatet på nettsiden", href=deep))
            add(_p(runs=runs, style="bullet2"))

    def add_chunk_references(chunks):
        chunks = chunks or []
        if not chunks:
            return
        add(_p(text="Kildehenvisninger:", style="quotehead"))
        for chunk in chunks:
            page = chunk.get("page")
            excerpt = (chunk.get("excerpt") or "").strip()
            deep = (chunk.get("deep_link") or "").strip()
            runs = []
            if page is not None:
                runs.append(_run(f"[Side {page}]  ", b=True))
            runs.append(_run(excerpt))
            if deep:
                runs.append(_run("  "))
                runs.append(_run("↗ åpne sitatet på nettsiden", href=deep))
            add(_p(runs=runs, style="bullet2"))

    def structured_doc_body(entry):
        s = entry.get("structured") or {}
        notes = _spec_fields(cfg, "doc_notes")
        lead = [f for f in notes if f.get("lead")]
        tail = [f for f in notes if not f.get("lead")]

        def note(field):
            if not s.get(field["key"]):
                return
            add(_p(runs=[_run(f"{field['label']}: ", b=True), _run(str(s[field["key"]]))]))

        for field in lead:
            note(field)
        for field in _spec_fields(cfg, "doc_fields"):
            add_bullets(f"{field['label']}:", s.get(field["key"]))
        for field in tail:
            note(field)
        if not s:
            for finding in entry.get("findings", []):
                add(_p(text=finding, style="bullet"))
        add_chunk_references(entry.get("chunks"))

    def render_structured_findings_detail():
        by_title = {}
        for entry in per_doc:
            key = _norm_title(entry.get("tittel") or entry.get("filename") or "")
            if key and key not in by_title:
                by_title[key] = entry
        cited = set()
        add(_h(2, "Analyse per funn"))
        add(_p(text="Hva som er trukket ut av hvert dokument bak det enkelte funnet.", i=True))
        for item in items:
            add(_h(3, item.get("label", "")))
            if item.get("beskrivelse"):
                add(_p(text=item["beskrivelse"]))
            sources = item.get("sources") or []
            if not sources:
                add(_p(text="Ingen kilder er registrert for dette funnet.", i=True))
                continue
            for s in sources:
                if isinstance(s, dict):
                    tittel, pages = s.get("tittel") or "", s.get("pages") or []
                else:
                    tittel, pages = str(s), []
                entry = by_title.get(_norm_title(tittel))
                if entry is None:
                    runs = [_run(tittel, b=True)]
                    if pages:
                        runs.append(_run(f" (s. {', '.join(str(pg) for pg in pages)})"))
                    runs.append(_run("  — ingen utdrag tilgjengelig", i=True))
                    add(_p(runs=runs, style="bullet"))
                    continue
                cited.add(_norm_title(tittel))
                doc_heading(entry, 4)
                sd = entry.get("structured") or {}
                for field in _spec_fields(cfg, "doc_notes"):
                    if field.get("lead") and sd.get(field["key"]):
                        add(_p(runs=[_run(f"{field['label']}: ", b=True), _run(str(sd[field["key"]]))]))
                first = _spec_fields(cfg, "doc_fields")[:1]
                extracted = (sd.get(first[0]["key"]) if first else None) or entry.get("findings")
                add_bullets("Trukket ut fra dokumentet:", extracted)
                add_quotes(_chunks_for(entry, pages))
        leftovers = [e for e in per_doc
                     if _norm_title(e.get("tittel") or e.get("filename") or "") not in cited]
        if leftovers:
            add(_h(2, "Dokumenter uten sitater i funnene over"))
            for entry in leftovers:
                doc_heading(entry, 3)
                structured_doc_body(entry)

    def render_structured_report():
        top_fields  = _spec_fields(cfg, "agg_top_fields")
        item_fields = _spec_fields(cfg, "agg_item_fields")
        lead = [f for f in top_fields if f.get("lead")]
        tail = [f for f in top_fields if not f.get("lead")]
        if result.get("aggregated") and (items or any(result.get(f["key"]) for f in top_fields)):
            add(_h(2, "Syntese på tvers av dokumentene"))
            for field in lead:
                add_bullets(f"{field['label']}:", result.get(field["key"]))
            for item in items:
                add(_h(3, item.get("label", "")))
                if item.get("beskrivelse"):
                    add(_p(text=item["beskrivelse"]))
                for field in item_fields:
                    add_bullets(f"{field['label']}:", item.get(field["key"]))
                if item.get("sources"):
                    add(_p(runs=[_run("Kilder: "), _run(_source_labels(item["sources"]), i=True)]))
            for field in tail:
                add_bullets(f"{field['label']}:", result.get(field["key"]))
        if per_doc and result.get("aggregated") and items:
            render_structured_findings_detail()
        elif per_doc:
            add(_h(2, "Analyse per dokument"))
            for entry in per_doc:
                doc_heading(entry, 3)
                structured_doc_body(entry)

    def render_findings_detail():
        by_title = {}
        for entry in per_doc:
            key = _norm_title(entry.get("tittel") or entry.get("filename") or "")
            if key and key not in by_title:
                by_title[key] = entry
        cited = set()
        add(_h(2, "Funnene i detalj"))
        for item in items:
            add(_h(3, item.get("label", "")))
            if item.get("description"):
                add(_p(text=item["description"]))
            sources = item.get("sources") or []
            if not sources:
                add(_p(text="Ingen kilder er registrert for dette funnet.", i=True))
                continue
            for s in sources:
                if isinstance(s, dict):
                    tittel, pages = s.get("tittel") or "", s.get("pages") or []
                else:
                    tittel, pages = str(s), []
                key = _norm_title(tittel)
                entry = by_title.get(key)
                if entry is None:
                    runs = [_run(tittel, b=True)]
                    if pages:
                        runs.append(_run(f" (s. {', '.join(str(pg) for pg in pages)})"))
                    runs.append(_run("  — ingen sitater tilgjengelig", i=True))
                    add(_p(runs=runs, style="bullet"))
                    continue
                cited.add(key)
                doc_heading(entry, 4)
                add_quotes(_chunks_for(entry, pages))
        leftovers = [e for e in per_doc
                     if _norm_title(e.get("tittel") or e.get("filename") or "") not in cited]
        if leftovers:
            add(_h(2, "Dokumenter uten sitater i funnene over"))
            for entry in leftovers:
                doc_heading(entry, 3)
                for finding in entry.get("findings", []):
                    add(_p(text=finding, style="bullet"))
                add_quotes(entry.get("chunks") or [])

    # ── Header, shared by every shape ──
    add(_h(1, result.get("question", "Rapport")))
    add(_p(runs=[_run(f"Query type: {qt}", b=True)]))
    if idx:
        add(_p(text=f"Index: {idx}"))
    add(_p(text=f"Generert: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}"))
    add(_p(text=(f"{result.get('documents_visited', 0)} dokumenter besøkt · "
                 f"{result.get('documents_with_findings', 0)} med funn · "
                 f"{len(items)} resultater")))

    if cfg.get("structured"):
        render_structured_report()
        return blocks

    if items:
        add(_h(2, "Aggregerte funn"))
        for item in items:
            add(_h(3, item.get("label", "")))
            if item.get("description"):
                add(_p(text=item["description"]))
            for challenge in item.get("challenges") or []:
                add(_p(text=challenge, style="bullet"))
            if item.get("needs"):
                add(_p(text="Behov:", b=True))
                for need in item["needs"]:
                    add(_p(text=need, style="bullet"))
            if item.get("sources"):
                add(_p(runs=[_run("Kilder: "), _run(_source_labels(item["sources"]), i=True)]))

    if items:
        render_findings_detail()
    elif per_doc:
        add(_h(2, "Analyse per dokument"))
        for entry in per_doc:
            doc_heading(entry, 3)
            for finding in entry.get("findings", []):
                add(_p(text=finding, style="bullet"))
            add_quotes(entry.get("chunks") or [])

    return blocks


def _render_docx(blocks) -> bytes:
    """Render the block model to a Word document."""
    from docx import Document

    doc = Document()
    STYLE = {"bullet": "List Bullet", "bullet2": "List Bullet 2", "quotehead": "Intense Quote"}
    for blk in blocks:
        if blk["t"] == "heading":
            p = doc.add_heading("", level=blk["level"])
        else:
            style = STYLE.get(blk.get("style"))
            p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
        for run in blk["runs"]:
            if run.get("href"):
                _add_hyperlink(p, run["href"], run["s"])
            else:
                r = p.add_run(run["s"])
                if run.get("b"):
                    r.bold = True
                if run.get("i"):
                    r.italic = True
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _render_pdf(blocks) -> bytes:
    """Render the block model to a PDF (reportlab, pure Python — no Word/LibreOffice).
    Same content as the .docx; layout is reportlab's own."""
    import html as _html
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, ListFlowable, ListItem

    ss = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=10.5, leading=15, spaceAfter=4)
    hstyles = {
        1: ParagraphStyle("H1", parent=ss["Heading1"], spaceBefore=2, spaceAfter=8),
        2: ParagraphStyle("H2", parent=ss["Heading2"], spaceBefore=14, spaceAfter=6),
        3: ParagraphStyle("H3", parent=ss["Heading3"], spaceBefore=10, spaceAfter=4),
        4: ParagraphStyle("H4", parent=ss["Heading4"], spaceBefore=8, spaceAfter=3),
    }

    def inline(runs):
        out = []
        for r in runs:
            # reportlab's mini-markup is XML; the arrow glyph isn't in the base
            # font, so drop it in the PDF (the link text still reads fine).
            t = _html.escape((r["s"] or "").replace("↗", "")).replace("\n", "<br/>")
            if r.get("href"):
                href = _html.escape(r["href"], quote=True)
                t = f'<a href="{href}" color="#0563C1"><u>{t}</u></a>'
            else:
                if r.get("b"):
                    t = f"<b>{t}</b>"
                if r.get("i"):
                    t = f"<i>{t}</i>"
            out.append(t)
        return "".join(out) or "&nbsp;"

    flow = []
    for blk in blocks:
        if blk["t"] == "heading":
            flow.append(Paragraph(inline(blk["runs"]), hstyles.get(blk["level"], hstyles[4])))
            continue
        para = Paragraph(inline(blk["runs"]), body)
        style = blk.get("style")
        if style in ("bullet", "bullet2"):
            indent = 14 if style == "bullet" else 30
            flow.append(ListFlowable(
                [ListItem(para, leftIndent=indent + 8, value="•")],
                bulletType="bullet", start="•", leftIndent=indent, bulletFontSize=7,
            ))
        else:
            flow.append(para)

    buf = BytesIO()
    SimpleDocTemplate(
        buf, pagesize=A4, title="Rapport",
        topMargin=18 * mm, bottomMargin=18 * mm, leftMargin=20 * mm, rightMargin=20 * mm,
    ).build(flow)
    return buf.getvalue()


# format → mimetype of the download
REPORT_FORMATS = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf":  "application/pdf",
}


def render_report(result: dict, cfg: dict, fmt: str) -> bytes:
    """The report for one finished analysis, as .docx or .pdf bytes."""
    blocks = _report_blocks(result, cfg or {})
    return _render_docx(blocks) if fmt == "docx" else _render_pdf(blocks)
