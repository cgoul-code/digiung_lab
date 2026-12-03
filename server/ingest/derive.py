"""LLM-assisted metadata extraction for the admin form."""
import os

from server import config

DERIVE_META_SYSTEM = (
    "Du er en bibliotekar som leser norske rapporter og presentasjoner og trekker ut "
    "strukturerte metadata. Svar KUN med ett gyldig JSON-objekt — ingen forklaring, "
    "ingen kodeblokk. Skriv på norsk. Sett et felt til null hvis det ikke kan utledes "
    "trygt fra teksten (ikke gjett).\n\n"
    "JSON-felter:\n"
    "- tittel: dokumentets tittel.\n"
    "- segment: kort tematisk segment/kategori (f.eks. \"Psykisk helse\", \"Kriminalitet\").\n"
    "- publisert_av: utgiver, organisasjon eller forfatter som står bak.\n"
    "- publisert_arstall: utgivelsesår som heltall (f.eks. 2024), ellers null.\n"
    "- type_kilde: type kilde, f.eks. \"Forskningsrapport\", \"Brukerundersøkelse\", "
    "\"Veileder\", \"Statistikk\", \"Nettartikkel\", \"Presentasjon\".\n"
    "- malgruppe: målgruppen dokumentet handler om eller retter seg mot, hvis relevant, ellers null.\n"
    "- antall_deltakere: KUN hvis dokumentet er en bruker-/spørreundersøkelse eller studie med "
    "et oppgitt antall deltakere/respondenter — oppgi tallet (som tekst). Ellers null.\n"
    "- oppsummering: en kort, dekkende oppsummering på 3-6 setninger."
)


DERIVE_META_KEYS = (
    "tittel", "segment", "publisert_av", "publisert_arstall",
    "type_kilde", "malgruppe", "antall_deltakere", "oppsummering",
)


def derive_metadata_from_file(model, tmp_path: str, fname: str, max_chars: int = 20000) -> dict:
    """Extract text from a PDF/PPTX/DOCX on disk and ask the LLM for structured
    metadata. Returns a dict limited to the known metadata keys."""
    from pathlib import Path
    from langchain_core.messages import SystemMessage, HumanMessage
    from llama_index.readers.file import PDFReader, PptxReader
    from aggregate_workflow import _parse_json_block
    from utils.create_lab_vectorindex.ingest_pdfs import docx_full_text

    suffix = os.path.splitext(fname)[1].lower()
    if suffix == ".doc":
        raise ValueError(
            "Gammelt Word-format (.doc) støttes ikke. Lagre dokumentet som .docx."
        )
    if suffix == ".docx":
        # python-docx, matching the ingest path (avoids the docx2txt reader).
        text = docx_full_text(tmp_path)
    else:
        reader = PptxReader() if suffix in (".pptx", ".ppt") else PDFReader()
        pages = reader.load_data(file=Path(tmp_path))
        text = "\n\n".join((getattr(p, "text", "") or "") for p in pages).strip()
    if not text:
        raise ValueError("Fant ingen tekst i dokumentet (kan være skannet/bilde-PDF).")
    text = text[:max_chars]

    prompt = (
        f"Filnavn: {fname}\n\n"
        f"Dokumenttekst (kan være avkortet):\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Returner JSON-objektet med metadata."
    )
    response = model.invoke([
        SystemMessage(content=DERIVE_META_SYSTEM),
        HumanMessage(content=prompt),
    ])
    parsed = _parse_json_block(response.content or "")

    out = {}
    for k in DERIVE_META_KEYS:
        v = parsed.get(k)
        if v is None:
            continue
        if k == "publisert_arstall":
            try:
                out[k] = int(str(v).strip())
            except (TypeError, ValueError):
                pass
        else:
            s = str(v).strip()
            if s:
                out[k] = s
    return out


def derive_metadata_from_entry(model, entry: dict, index_name: str, max_chars: int = 20000) -> dict:
    """Derive metadata for an already-stored entry (file or URL) by loading it
    through the same reader path used during ingestion. `model` is the chat model
    to ask (the extract model, resolved by the handler)."""
    from langchain_core.messages import SystemMessage, HumanMessage
    from aggregate_workflow import _parse_json_block
    from utils.create_lab_vectorindex.ingest_pdfs import load_entry_as_documents

    pages = load_entry_as_documents(entry, data_dir=config.DATA_DIR, index_name=index_name)
    text = "\n\n".join((getattr(p, "text", "") or "") for p in pages).strip()
    if not text:
        raise ValueError("Fant ingen tekst i dokumentet (kan være skannet/bilde-PDF).")
    text = text[:max_chars]

    fname = os.path.basename((entry.get("filnavn") or entry.get("url") or "").replace("\\", "/"))
    prompt = (
        f"Filnavn: {fname}\n\n"
        f"Dokumenttekst (kan være avkortet):\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Returner JSON-objektet med metadata."
    )
    response = model.invoke([
        SystemMessage(content=DERIVE_META_SYSTEM),
        HumanMessage(content=prompt),
    ])
    parsed = _parse_json_block(response.content or "")

    out = {}
    for k in DERIVE_META_KEYS:
        v = parsed.get(k)
        if v is None:
            continue
        if k == "publisert_arstall":
            try:
                out[k] = int(str(v).strip())
            except (TypeError, ValueError):
                pass
        else:
            s = str(v).strip()
            if s:
                out[k] = s
    return out
