"""Per-user conversation history.

Stored as one JSON file per user on the (durable) index file share so the
conversation log follows the user across devices/browsers. When auth is off
(or local dev) there's no identity → the client keeps its per-browser log.
"""
import asyncio
import logging
import os
import re

from quart import Blueprint, jsonify, request

from server import config
from server.auth import current_user
from server.storage import json_store

bp = Blueprint("history", __name__)


def _user_history_path(user: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.@-]", "_", user) or "_anonymous"
    return os.path.join(config.USER_HISTORY_DIR, f"{safe}.json")


@bp.get("/me")
async def whoami():
    return jsonify({"user": current_user()})


@bp.get("/history")
async def get_history():
    user = current_user()
    if not user:
        return jsonify({"history": [], "user": None})
    try:
        data = await asyncio.to_thread(json_store.read_json, _user_history_path(user))
        if isinstance(data, list):
            return jsonify({"history": data, "user": user})
    except Exception:
        logging.warning("Could not read history for %s", user, exc_info=True)
    return jsonify({"history": [], "user": user})


@bp.put("/history")
async def put_history():
    user = current_user()
    if not user:
        # No identity → nothing to persist server-side; client keeps it locally.
        return jsonify({"ok": False, "user": None, "stored": False})
    body = await request.get_json(force=True, silent=True)
    items = body.get("history") if isinstance(body, dict) else body
    if not isinstance(items, list):
        return jsonify({"error": "Expected a JSON list or {history: [...]}"}), 400
    items = items[:config.HISTORY_MAX_SERVER]
    try:
        await asyncio.to_thread(json_store.write_json, _user_history_path(user), items, indent=None)
    except Exception as e:
        logging.error("Could not write history for %s: %s", user, e, exc_info=True)
        return jsonify({"error": "Could not persist history"}), 500
    return jsonify({"ok": True, "user": user, "stored": True, "count": len(items)})
