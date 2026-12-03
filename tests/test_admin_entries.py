"""Characterization: /admin/entries*, file download, reports, derive-metadata."""
import io
import json

import pytest
from werkzeug.datastructures import FileStorage

from tests.conftest import BANK, DOCS, read_store, write_store
from tests.pdf_fixtures import make_pdf
from server.state import current as current_state


def upload(content: bytes, filename: str = "ny.pdf"):
    return {"file": FileStorage(io.BytesIO(content), filename=filename, content_type="application/pdf")}


# ── GET /admin/entries, /admin/entries/stats, /admin/reports ──────────────────

async def test_list_entries(client, seeded_bank):
    body = await (await client.get(f"/admin/entries?index_name={seeded_bank}")).get_json()
    assert body["index_name"] == seeded_bank
    assert [e["tittel"] for e in body["entries"]] == [d["tittel"] for d in DOCS]
    body = await (await client.get("/admin/entries?index_name=ukjent")).get_json()
    assert body == {"index_name": "ukjent", "entries": []}
    assert (await client.get("/admin/entries?index_name=")).status_code == 400


async def test_entry_stats_not_loaded_and_loaded(client, seeded_bank, qs, paths):
    body = await (await client.get(f"/admin/entries/stats?index_name={seeded_bank}")).get_json()
    assert body == {"index_name": seeded_bank, "documents": 2, "pages": {}, "index_loaded": False}


async def test_entry_stats_loaded(client, built_bank):
    body = await (await client.get(f"/admin/entries/stats?index_name={built_bank}")).get_json()
    assert body["index_loaded"] is True
    assert body["pages"] == {f"data/{built_bank}/{d['file']}": 1 for d in DOCS}


async def test_reports_dedup_across_banks(client, paths):
    e1 = {"tittel": "B-dok", "filnavn": "data/a/x.pdf"}
    e2 = {"tittel": "A-dok", "url": "https://example.org/a"}
    write_store(paths, {"a": [e1, e2], "b": [{"tittel": "B-dok", "filnavn": "data/b/x.pdf"}]})
    body = await (await client.get("/admin/reports")).get_json()
    assert body == {"reports": [
        {"key": "https://example.org/a", "tittel": "A-dok", "kind": "url", "entry": e2, "indexes": ["a"]},
        # Deduped by basename: the same file name in two banks is one report.
        {"key": "x.pdf", "tittel": "B-dok", "kind": "file", "entry": e1, "indexes": ["a", "b"]},
    ]}


# ── POST /admin/entries (JSON) ────────────────────────────────────────────────

async def test_add_url_entry_and_duplicate(client, paths, seeded_bank):
    entry = {"url": "https://example.org/rapport", "tittel": "Nettrapport"}
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", json=entry)
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": True, "entry": entry}
    assert read_store(paths)[seeded_bank][-1] == entry

    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", json=entry)
    assert resp.status_code == 409
    assert await resp.get_json() == {"error": f"Entry with key '{entry['url']}' already exists",
                                     "code": "duplicate", "conflict_key": entry["url"]}


async def test_add_json_entry_overwrite_carries_metadata(client, paths, seeded_bank):
    url = "https://example.org/rapport"
    await client.post(f"/admin/entries?index_name={seeded_bank}",
                      json={"url": url, "tittel": "Gammel", "segment": "S"})
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}",
                             json={"url": url, "tittel": "Ny", "overwrite": True})
    body = await resp.get_json()
    assert body["ok"] is True and body["replaced_key"] == url
    assert body["entry"] == {"url": url, "tittel": "Ny", "segment": "S"}
    assert body["purged"] == {"manifest_cleared": False, "error": ""}
    assert len([e for e in read_store(paths)[seeded_bank] if e.get("url") == url]) == 1


async def test_add_json_entry_validation(client, seeded_bank):
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", json={"tittel": "x"})
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Entry must include 'url' or 'filnavn'"}
    # filnavn must stay inside DATA_DIR.
    for bad in ("/etc/passwd", "../../etc/passwd"):
        resp = await client.post(f"/admin/entries?index_name={seeded_bank}", json={"filnavn": bad})
        assert resp.status_code == 400, bad
    resp = await client.post("/admin/entries?index_name=bad name", json={"url": "https://x"})
    assert resp.status_code == 400


# ── POST /admin/entries (multipart upload) ────────────────────────────────────

async def test_upload_new_file(client, qs, paths, seeded_bank):
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}",
                             form={"tittel": "Opplastet", "publisert_arstall": "2021", "segment": "S"},
                             files=upload(make_pdf(["Ny fil"]), "C:\\Users\\x\\ny.pdf"))
    assert resp.status_code == 200
    body = await resp.get_json()
    dest = paths.data_dir / seeded_bank / "ny.pdf"  # basename only
    assert dest.is_file()
    assert body["entry"]["filnavn"] == str(dest)    # absolute path is stored
    assert body["entry"]["publisert_arstall"] == 2021
    assert body["entry"]["antall_deltakere"] is None
    assert set(body["entry"]) == {
        "tittel", "filnavn", "publisert_arstall", "publisert_av", "type_kilde", "malgruppe",
        "antall_deltakere", "segment", "dokumentkategori", "oppsummering", "kilde_url", "kilde_type"}


@pytest.mark.parametrize("filename,fragment", [
    ("gammel.doc", "Gammelt Word-format"),
    ("bilde.png", "Filtypen '.png' støttes ikke"),
])
async def test_upload_rejects_unsupported_type(client, seeded_bank, filename, fragment):
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", files=upload(b"x", filename))
    assert resp.status_code == 400
    assert fragment in (await resp.get_json())["error"]


async def test_upload_without_file(client, seeded_bank):
    # Multipart, but the file sits under another field name.
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", form={"tittel": "x"},
                             files={"vedlegg": upload(b"x")["file"]})
    assert resp.status_code == 400
    assert await resp.get_json() == {"error": "Missing 'file' in multipart body"}
    # A plain form post is not multipart: it goes down the JSON path and fails there.
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", form={"tittel": "x"})
    assert resp.status_code == 400


async def test_upload_replace_key_swaps_url_entry(client, paths, seeded_bank):
    url = "https://example.org/blokkert.pdf"
    await client.post(f"/admin/entries?index_name={seeded_bank}",
                      json={"url": url, "tittel": "Blokkert", "publisert_av": "Dep"})
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}",
                             form={"replace_key": url}, files=upload(make_pdf(["kopi"]), "kopi.pdf"))
    body = await resp.get_json()
    assert resp.status_code == 200
    assert body["replaced_key"] == url
    assert body["entry"]["tittel"] == "Blokkert"        # carried over
    assert body["entry"]["kilde_url"] == url            # defaults to the old URL
    assert body["entry"]["kilde_type"] == "pdf"
    assert "url" not in body["entry"]
    keys = [e.get("url") or e.get("filnavn") for e in read_store(paths)[seeded_bank]]
    assert url not in keys

    resp = await client.post(f"/admin/entries?index_name={seeded_bank}",
                             form={"replace_key": "finnes-ikke"}, files=upload(make_pdf(["x"]), "y.pdf"))
    assert resp.status_code == 404


async def test_upload_duplicate_is_409(client, seeded_bank):
    url = f"/admin/entries?index_name={seeded_bank}"
    await client.post(url, files=upload(make_pdf(["v1"]), "dup.pdf"))
    resp = await client.post(url, files=upload(make_pdf(["v2"]), "dup.pdf"))
    assert resp.status_code == 409
    assert (await resp.get_json())["code"] == "duplicate"


async def test_rejected_duplicate_upload_keeps_original_file(client, paths, seeded_bank):
    """Audit H6: a rejected (409) upload must not clobber the original."""
    url = f"/admin/entries?index_name={seeded_bank}"
    original, other = make_pdf(["versjon en"]), make_pdf(["versjon to"])
    await client.post(url, files=upload(original, "dup.pdf"))
    resp = await client.post(url, files=upload(other, "dup.pdf"))
    assert resp.status_code == 409
    assert (paths.data_dir / seeded_bank / "dup.pdf").read_bytes() == original
    assert sorted(p.name for p in (paths.data_dir / seeded_bank).iterdir()) == sorted(
        [d["file"] for d in DOCS] + ["dup.pdf"])  # no temp file left behind


async def test_upload_onto_file_of_relative_key_entry_is_duplicate(client, paths, seeded_bank):
    """The seeded entries use a relative filnavn; uploading the same file name
    gives an absolute key, but it is the same file and must not be overwritten."""
    target = paths.data_dir / seeded_bank / DOCS[0]["file"]
    before = target.read_bytes()
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}",
                             files=upload(make_pdf(["noe annet"]), DOCS[0]["file"]))
    assert resp.status_code == 409
    assert (await resp.get_json())["conflict_key"] == f"data/{seeded_bank}/{DOCS[0]['file']}"
    assert target.read_bytes() == before
    # With overwrite the file and the entry are replaced together.
    resp = await client.post(f"/admin/entries?index_name={seeded_bank}", form={"overwrite": "true"},
                             files=upload(make_pdf(["noe annet"]), DOCS[0]["file"]))
    body = await resp.get_json()
    assert body["replaced_key"] == f"data/{seeded_bank}/{DOCS[0]['file']}"
    assert target.read_bytes() != before
    entries = read_store(paths)[seeded_bank]
    assert len(entries) == 2 and entries[0]["tittel"] == DOCS[0]["tittel"]


async def test_upload_overwrite_clears_manifest_key(client, qs, paths, built_bank):
    key = str(paths.data_dir / built_bank / "ny.pdf")
    url = f"/admin/entries?index_name={built_bank}"
    await client.post(url, files=upload(make_pdf(["v1"]), "ny.pdf"))
    manifest = paths.index_storage / built_bank / "_ingested_docs.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) + [key]))

    resp = await client.post(url, form={"overwrite": "true"}, files=upload(make_pdf(["v2"]), "ny.pdf"))
    body = await resp.get_json()
    assert body["replaced_key"] == key
    assert body["purged"] == {"manifest_cleared": True, "error": ""}
    assert key not in json.loads(manifest.read_text())


# ── PUT / DELETE /admin/entries ───────────────────────────────────────────────

async def test_update_entry_relabels_loaded_index(client, qs, paths, built_bank):
    key = f"data/{built_bank}/{DOCS[0]['file']}"
    resp = await client.put(f"/admin/entries?index_name={built_bank}&key={key}",
                            json={"tittel": "Nytt navn", "filnavn": "forsøk/på/ny/nøkkel.pdf"})
    body = await resp.get_json()
    assert resp.status_code == 200
    assert body["entry"]["tittel"] == "Nytt navn"
    assert body["entry"]["filnavn"] == key               # key fields can't change
    assert body["nodes_updated"] >= 1
    idx = current_state().indexes.indexes[built_bank]["index"]
    titles = {n.metadata["tittel"] for n in idx.docstore.docs.values()
              if n.metadata.get("filename") == DOCS[0]["file"]}
    assert titles == {"Nytt navn"}


async def test_update_entry_errors(client, seeded_bank):
    assert (await client.put(f"/admin/entries?index_name={seeded_bank}", json={})).status_code == 400
    resp = await client.put(f"/admin/entries?index_name={seeded_bank}&key=nope", json={})
    assert resp.status_code == 404
    assert await resp.get_json() == {"error": "Entry not found"}


async def test_update_entry_not_loaded_reports_zero_nodes(client, seeded_bank):
    key = f"data/{seeded_bank}/{DOCS[0]['file']}"
    body = await (await client.put(f"/admin/entries?index_name={seeded_bank}&key={key}",
                                   json={"segment": "Ny"})).get_json()
    assert body["nodes_updated"] == 0


async def test_update_entry_does_not_add_null_key_fields(client, paths, seeded_bank):
    """Audit M6: PUT wrote 'url': null into file entries (and 'filnavn': null into URL entries)."""
    key = f"data/{seeded_bank}/{DOCS[0]['file']}"
    await client.put(f"/admin/entries?index_name={seeded_bank}&key={key}",
                     json={"segment": "Ny", "url": "https://example.org/forsøk"})
    stored = read_store(paths)[seeded_bank][0]
    assert "url" not in stored and stored["filnavn"] == key and stored["segment"] == "Ny"
    write_store(paths, {seeded_bank: [{"tittel": "Side", "url": "https://example.org/a"}]})
    await client.put(f"/admin/entries?index_name={seeded_bank}&key=https://example.org/a",
                     json={"segment": "Ny"})
    assert read_store(paths)[seeded_bank] == [{"tittel": "Side", "url": "https://example.org/a", "segment": "Ny"}]


async def test_delete_entry(client, paths, seeded_bank):
    key = f"data/{seeded_bank}/{DOCS[0]['file']}"
    resp = await client.delete(f"/admin/entries?index_name={seeded_bank}&key={key}")
    assert await resp.get_json() == {"ok": True, "removed_key": key}
    assert len(read_store(paths)[seeded_bank]) == 1
    # File on disk is left alone; the next build prunes the nodes.
    assert (paths.data_dir / seeded_bank / DOCS[0]["file"]).is_file()
    assert (await client.delete(f"/admin/entries?index_name={seeded_bank}&key={key}")).status_code == 404
    assert (await client.delete(f"/admin/entries?index_name={seeded_bank}")).status_code == 400


# ── GET /admin/file and /document/file ────────────────────────────────────────

@pytest.mark.parametrize("route", ["/admin/file", "/document/file"])
async def test_file_download_inline_and_attachment(client, paths, seeded_bank, route):
    key = f"data/{seeded_bank}/{DOCS[0]['file']}"
    resp = await client.get(f"{route}?index_name={seeded_bank}&key={key}")
    assert resp.status_code == 200
    assert resp.mimetype == "application/pdf"
    assert await resp.get_data() == (paths.data_dir / seeded_bank / DOCS[0]["file"]).read_bytes()
    assert "attachment" not in resp.headers.get("Content-Disposition", "")

    resp = await client.get(f"{route}?index_name={seeded_bank}&key={key}&download=1")
    assert resp.headers["Content-Disposition"].startswith("attachment")


async def test_file_download_validation(client, paths, seeded_bank):
    base = "/document/file"
    assert (await client.get(f"{base}?index_name=../x&key=a")).status_code == 400
    assert (await client.get(f"{base}?index_name={seeded_bank}")).status_code == 400
    assert (await client.get(f"{base}?index_name={seeded_bank}&key=ukjent.pdf")).status_code == 404


async def test_file_download_url_entry_is_409(client, paths):
    write_store(paths, {BANK: [{"url": "https://example.org/side"}]})
    resp = await client.get(f"/document/file?index_name={BANK}&key=https://example.org/side")
    assert resp.status_code == 409
    assert (await resp.get_json())["url"] == "https://example.org/side"


async def test_file_download_refuses_paths_outside_data_dir(client, paths):
    # A crafted store entry pointing at a real file outside DATA_DIR.
    secret = paths.root / "hemmelig.pdf"
    secret.write_bytes(b"%PDF secret")
    write_store(paths, {BANK: [{"filnavn": str(secret)}, {"filnavn": "../hemmelig.pdf"}]})
    for key in (str(secret), "../hemmelig.pdf"):
        resp = await client.get(f"/document/file?index_name={BANK}&key={key}")
        assert resp.status_code in (403, 404), key
        assert await resp.get_data() != b"%PDF secret"


async def test_file_outside_data_dir_looks_like_a_missing_file(client, paths):
    """Review #7: an existing file outside DATA_DIR must answer exactly like a
    missing one, or the endpoint is an existence oracle."""
    (paths.cwd / "finnes.pdf").write_bytes(b"%PDF")  # resolved relative to the working dir
    write_store(paths, {BANK: [{"filnavn": "finnes.pdf"}, {"filnavn": "finnes_ikke.pdf"}]})
    answers = []
    for key in ("finnes.pdf", "finnes_ikke.pdf"):
        resp = await client.get(f"/document/file?index_name={BANK}&key={key}")
        answers.append((resp.status_code, await resp.get_json()))
    assert answers[0] == answers[1] == (404, {"error": "Filen finnes ikke på serveren lenger."})


async def test_file_download_missing_relative_file_is_404_not_403(client, paths, seeded_bank):
    (paths.data_dir / seeded_bank / DOCS[0]["file"]).unlink()
    key = f"data/{seeded_bank}/{DOCS[0]['file']}"
    resp = await client.get(f"/document/file?index_name={seeded_bank}&key={key}")
    assert resp.status_code == 404


async def test_file_download_missing_file_is_404(client, paths, seeded_bank):
    (paths.data_dir / seeded_bank / DOCS[0]["file"]).unlink()
    write_store(paths, {seeded_bank: [{"filnavn": str(paths.data_dir / seeded_bank / DOCS[0]["file"])}]})
    key = str(paths.data_dir / seeded_bank / DOCS[0]["file"])
    resp = await client.get(f"/document/file?index_name={seeded_bank}&key={key}")
    assert resp.status_code == 404
    assert await resp.get_json() == {"error": "Filen finnes ikke på serveren lenger."}


# ── POST /admin/derive-metadata ───────────────────────────────────────────────

async def test_derive_metadata_from_upload(client, fake_llm):
    resp = await client.post("/admin/derive-metadata", files=upload(make_pdf(["En rapport"]), "r.pdf"))
    assert resp.status_code == 200
    assert await resp.get_json() == {"ok": True, "metadata": {
        "tittel": "Avledet tittel", "publisert_arstall": 2023, "publisert_av": "Testutgiver"}}
    assert "En rapport" in fake_llm.calls[-1][-1].content


async def test_derive_metadata_from_entry(client, seeded_bank):
    key = f"data/{seeded_bank}/{DOCS[0]['file']}"
    resp = await client.post("/admin/derive-metadata", json={"index_name": seeded_bank, "key": key})
    assert (await resp.get_json())["metadata"]["tittel"] == "Avledet tittel"


async def test_derive_metadata_errors(client, seeded_bank):
    assert (await client.post("/admin/derive-metadata", json={})).status_code == 400
    resp = await client.post("/admin/derive-metadata", json={"index_name": seeded_bank, "key": "x"})
    assert resp.status_code == 404
    resp = await client.post("/admin/derive-metadata", files=upload(b"x", "a.txt"))
    assert resp.status_code == 415
    # An unreadable PDF surfaces as 502 with a generic message (no exception text).
    resp = await client.post("/admin/derive-metadata", files=upload(b"not a pdf", "a.pdf"))
    assert resp.status_code == 502
    assert await resp.get_json() == {"error": "Kunne ikke avlede metadata."}


async def test_upload_with_long_name(client, paths, seeded_bank):
    """Review #4: a name near the 255-byte limit must still upload; a longer
    one is a 400, not an unhandled 500."""
    url = f"/admin/entries?index_name={seeded_bank}"
    name = "æ" * 120 + ".pdf"  # 244 bytes
    resp = await client.post(url, files=upload(make_pdf(["lang"]), name))
    assert resp.status_code == 200, await resp.get_data(as_text=True)
    assert (paths.data_dir / seeded_bank / name).is_file()
    resp = await client.post(url, files=upload(make_pdf(["for lang"]), "æ" * 130 + ".pdf"))
    assert resp.status_code == 400
    assert "for langt" in (await resp.get_json())["error"]
