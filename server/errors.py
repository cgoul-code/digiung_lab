"""Error responses shared by several routes."""
from quart import jsonify


def too_busy(what: str):
    """429 when the cap on concurrent jobs of one kind is reached."""
    return jsonify({"error": f"For mange {what} kjører akkurat nå. Prøv igjen om litt.",
                    "code": "too_many_jobs"}), 429
