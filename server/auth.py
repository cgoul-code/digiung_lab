"""Who is calling. Identity comes from App Service Authentication ("Easy
Auth"): the signed-in Entra ID user's UPN is injected as the
X-MS-CLIENT-PRINCIPAL-NAME header. No access control is enforced here."""
import base64
import json
from typing import Optional

from quart import request


def current_user() -> Optional[str]:
    """Return the signed-in user's identifier, or None when unauthenticated."""
    name = (request.headers.get("X-MS-CLIENT-PRINCIPAL-NAME") or "").strip()
    if not name:
        raw = request.headers.get("X-MS-CLIENT-PRINCIPAL")
        if raw:
            try:
                claims = json.loads(base64.b64decode(raw)).get("claims", [])
                for c in claims:
                    if c.get("typ") in ("preferred_username", "emails",
                                        "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress"):
                        name = (c.get("val") or "").strip()
                        if name:
                            break
            except Exception:
                name = ""
    return name or None
