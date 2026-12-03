"""Checks on caller-supplied values: names, file names, numbers."""
import hashlib
import os
import re

from quart import request

from server import config

# Document types the ingest pipeline can actually read; anything else is rejected
# at upload time rather than stored and failing silently later.
ALLOWED_UPLOAD_EXTS = {".pdf", ".pptx", ".ppt", ".docx"}

MAX_FILENAME_BYTES = 255  # the usual file-system limit for one name

# Bounds for caller-supplied numbers. Each one multiplies LLM work or context.
MAX_QUERY_TOP_K = 50
MAX_N_PERSONAS = 20
MAX_CHUNKS_PER_DOC = 32


def text_fingerprint(text) -> str:
    """For logs: the length and a short hash of a user's question, never the
    text itself (it may contain personal data and ends up in App Insights)."""
    t = text if isinstance(text, str) else ""
    return f"len={len(t)} sha256={hashlib.sha256(t.encode('utf-8')).hexdigest()[:12]}"


def num_param(value, field: str, default, lo, hi, cast=int):
    """`value` as a number within [lo, hi], or `default` when absent. Raises
    ValueError (→ 400) for anything else, instead of letting int()/float()
    blow up as a 500."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"«{field}» må være et tall.")
    try:
        v = cast(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"«{field}» må være et tall.") from None
    if not (lo <= v <= hi):  # also rejects NaN
        raise ValueError(f"«{field}» må være mellom {lo} og {hi}.")
    return v


def last_param():
    """The ?last= event offset of a job poll."""
    return num_param(request.args.get("last"), "last", 0, 0, 10**9)


def safe_index_name(name: str) -> str:
    if not name or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError(f"Invalid index_name: {name!r}")
    # Names starting with "_" are the server's own folders under INDEX_STORAGE
    # and DATA_DIR (e.g. _user_history); a bank by that name could overwrite
    # or delete them (audit H2).
    if name.startswith("_"):
        raise ValueError(f"Banknavn som starter med «_» er reservert: {name!r}")
    return name


def safe_filename(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/"))
    if not base or base in (".", "..") or "/" in base or "\\" in base:
        raise ValueError(f"Invalid filename: {name!r}")
    if len(base.encode("utf-8")) > MAX_FILENAME_BYTES:
        raise ValueError(f"Filnavnet er for langt (over {MAX_FILENAME_BYTES} byte). "
                         "Gi filen et kortere navn og last den opp på nytt.")
    return base


def check_upload_ext(fname: str) -> None:
    """Reject upload filenames whose extension the ingest pipeline can't read."""
    ext = os.path.splitext(fname)[1].lower()
    if ext in ALLOWED_UPLOAD_EXTS:
        return
    if ext == ".doc":
        raise ValueError(
            "Gammelt Word-format (.doc) støttes ikke. Lagre dokumentet som .docx "
            "(Fil → Lagre som → Word-dokument) og last det opp på nytt."
        )
    raise ValueError(
        f"Filtypen '{ext or '(ingen)'}' støttes ikke. "
        f"Tillatte typer: {', '.join(sorted(ALLOWED_UPLOAD_EXTS))}."
    )


def validate_json_filnavn(filnavn: str) -> None:
    """A JSON-supplied `filnavn` must resolve to a path inside DATA_DIR — otherwise
    a crafted entry could point ingest/metadata reads at an arbitrary server file
    (LFI). Absolute paths outside DATA_DIR and traversal are rejected. Any index's
    subdirectory under DATA_DIR is allowed, so cross-index seeding still works."""
    if not filnavn:
        return
    root = os.path.realpath(config.DATA_DIR)
    real = os.path.realpath(filnavn if os.path.isabs(filnavn) else os.path.join(root, filnavn))
    if not (real == root or real.startswith(root + os.sep)):
        raise ValueError("Ugyldig 'filnavn' — må ligge i dokumentområdet (DATA_DIR).")


def files_dir_for(index_name: str) -> str:
    return os.path.join(config.DATA_DIR, safe_index_name(index_name))
