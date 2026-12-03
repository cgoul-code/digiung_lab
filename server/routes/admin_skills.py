"""Admin: skills and which banks offer them."""
import re

from quart import Blueprint, jsonify, request

from server.skills.service import clean_skill, parse_skill_markdown, skill_key_from
from server.storage import settings
from server.validation import (
    safe_index_name,
)

bp = Blueprint("admin_skills", __name__)

@bp.get("/admin/skills")
async def admin_list_skills():
    """Every skill, in full."""
    with settings.skills.lock:
        skills = settings.skills.load()
    out = [{"key": k, **s} for k, s in skills.items()]
    out.sort(key=lambda s: (s.get("label") or s["key"]).casefold())
    return jsonify({"skills": out})


@bp.post("/admin/skills")
async def admin_create_skill():
    """Create a skill from its fields, or from a Markdown file's text in
    `markdown`. Fields sent alongside the file win over its front matter."""
    body = await request.get_json(force=True) or {}
    raw = {}
    if isinstance(body.get("markdown"), str):
        raw.update(parse_skill_markdown(body["markdown"]))
    for f in ("label", "description", "prompt", "top_k", "dialog", "banks"):
        if body.get(f) not in (None, ""):
            raw[f] = body[f]
    try:
        skill = clean_skill(raw)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    with settings.skills.lock:
        skills = settings.skills.load()
        key = (body.get("key") or "").strip().lower()
        if key:
            if not re.fullmatch(r"[a-z0-9_]{2,40}", key):
                return jsonify({"error": "Ugyldig nøkkel. Bruk 2-40 tegn: små bokstaver, tall og understrek."}), 400
            if key in skills:
                return jsonify({"error": f"Skillen «{key}» finnes allerede."}), 409
        else:
            key = skill_key_from(skill["label"], skills)
        skills[key] = skill
        settings.skills.save(skills)
    return jsonify({"ok": True, "key": key, "skill": {"key": key, **skill}})


@bp.put("/admin/skills/<key>")
async def admin_update_skill(key):
    """Change a skill's fields; a Markdown file in `markdown` replaces the text
    fields it carries. Banks are kept unless sent."""
    body = await request.get_json(force=True) or {}
    raw = {}
    if isinstance(body.get("markdown"), str):
        raw.update({k: v for k, v in parse_skill_markdown(body["markdown"]).items() if v})
    for f in ("label", "description", "prompt", "top_k", "dialog", "banks"):
        if f in body:
            raw[f] = body[f]
    with settings.skills.lock:
        skills = settings.skills.load()
        if key not in skills:
            return jsonify({"error": f"Ukjent skill: {key}"}), 404
        try:
            skills[key] = clean_skill(raw, skills[key])
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        settings.skills.save(skills)
        skill = skills[key]
    return jsonify({"ok": True, "key": key, "skill": {"key": key, **skill}})


@bp.delete("/admin/skills/<key>")
async def admin_delete_skill(key):
    with settings.skills.lock:
        skills = settings.skills.load()
        if skills.pop(key, None) is None:
            return jsonify({"error": f"Ukjent skill: {key}"}), 404
        settings.skills.save(skills)
    return jsonify({"ok": True, "key": key})


@bp.put("/admin/index-skills/<index_name>")
async def admin_set_index_skills(index_name):
    """Set which skills a bank offers — the bank is added to or dropped from
    each skill's own list."""
    try:
        safe_index_name(index_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    body = await request.get_json(force=True) or {}
    wanted = body.get("skills")
    if not isinstance(wanted, list):
        return jsonify({"error": "Forventet 'skills' som liste"}), 400
    wanted = {k for k in wanted if isinstance(k, str)}
    with settings.skills.lock:
        skills = settings.skills.load()
        for k, s in skills.items():
            banks = set(s.get("banks") or [])
            if k in wanted:
                banks.add(index_name)
            else:
                banks.discard(index_name)
            s["banks"] = sorted(banks)
        settings.skills.save(skills)
        on = sorted(k for k in wanted if k in skills)
    return jsonify({"ok": True, "index_name": index_name, "skills": on})
