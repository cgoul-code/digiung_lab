"""Deep links into web sources.

Make citations point straight at the cited material:
  - web PDF (has a page number) → <url>#page=N  (browser PDF viewer)
  - web HTML page (no page)     → <url>#:~:text=…  (W3C Text Fragment;
      Chrome/Edge & Safari 16.1+ scroll to and highlight the passage,
      other browsers just open the page top)
"""
import re
from typing import Optional
from urllib.parse import quote

_SPA_FRAGMENT_MARKER = "/temabeskrivelse/"


def looks_like_web_url(s: Optional[str]) -> bool:
    return isinstance(s, str) and s.strip().lower().startswith(("http://", "https://"))


def source_deep_link(base_url: Optional[str], excerpt: Optional[str], page=None) -> str:
    """Build a deep link to the cited material on a web source.

    Returns "" when not applicable (non-web URL, SPA topic page whose text is
    rendered from JSON, or too little text to match reliably).
    """
    base = (base_url or "").strip()
    if not looks_like_web_url(base):
        return ""

    # A numeric page means this URL serves a PDF — link to the page directly.
    # (PDF labels can be non-numeric like 'iv'; those fall through.)
    try:
        page_num = int(str(page).strip()) if page not in (None, "") else None
    except (TypeError, ValueError):
        page_num = None
    if page_num is not None:
        return f"{base.split('#', 1)[0]}#page={page_num}"

    if _SPA_FRAGMENT_MARKER in base:
        return ""

    # The chunk text carries newlines where the page has block boundaries
    # (paragraphs, list items, headings). A Text Fragment anchor term cannot
    # span a block boundary, so we anchor *within a single block*: pick the
    # longest line (the most substantial paragraph) and build the anchors there.
    blocks = [re.sub(r"\s+", " ", ln).strip() for ln in (excerpt or "").splitlines()]
    blocks = [b for b in blocks if len(b) >= 20]
    if not blocks:
        whole = re.sub(r"\s+", " ", (excerpt or "")).strip()
        if len(whole) < 12:
            return ""
        blocks = [whole]

    target = max(blocks, key=len)
    words = target.split(" ")
    # Excerpts are often truncated mid-word — a partial trailing word would never
    # match the live page and break the whole highlight, so drop it.
    if len(words) > 3:
        words = words[:-1]

    enc = lambda s: quote(s, safe="")
    if len(words) > 14:
        # Range match (textStart,textEnd) within one block → highlights the
        # whole paragraph between the two anchors.
        directive = "text=" + enc(" ".join(words[:8])) + "," + enc(" ".join(words[-6:]))
    else:
        # Short paragraph: highlight it as one contiguous phrase.
        directive = "text=" + enc(" ".join(words))
    # Append the fragment directive after any existing #fragment.
    return f"{base}:~:{directive}" if "#" in base else f"{base}#:~:{directive}"


def citation_link(web_url, kilde_url, kilde_type, page, excerpt) -> str:
    """Best deep link for a citation, pointing at the original source.

    - URL-ingested web source       → page→#page else text fragment
    - materialized PDF (kilde_type)  → kilde_url#page=N (PDF page maps 1:1)
    - materialized HTML (kilde_type) → text fragment on the original page
      (the stored PDF's page number doesn't map to the web page)
    """
    if web_url:
        return source_deep_link(web_url, excerpt, page)
    if kilde_url and kilde_type == "pdf":
        return source_deep_link(kilde_url, excerpt, page)
    if kilde_url and kilde_type == "html":
        return source_deep_link(kilde_url, excerpt, None)
    return ""
