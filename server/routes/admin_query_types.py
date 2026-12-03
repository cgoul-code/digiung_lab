"""Admin: analysemaler (query types) — list, suggest, compose, create, edit,
move to/from the built-ins, delete."""
import asyncio
import logging

from quart import Blueprint, jsonify, request

from aggregate_workflow import QUERY_TYPES
from server import state
from server.analysis.query_types import (
    CUSTOM_QT_REQUIRED,
    CUSTOM_QT_SPEC_FIELDS,
    CUSTOM_QT_TEXT_FIELDS,
    effective_cfg,
    effective_query_types,
    query_type_locked,
    safe_qt_key,
    suggest_query_type,
)
from server.analysis.wizard import check_aggregate_prompt, clean_wizard_spec, compose_wizard_prompts, wizard_config
from server.storage import settings

bp = Blueprint("admin_query_types", __name__)


@bp.get("/admin/query-types")
async def admin_list_query_types():
    """Every analysetype with its effective text, and whether it can be deleted.

    Labels for the built-ins live in the client, so they are reported as-is and
    only custom types carry one here."""
    eff = effective_query_types()
    overrides = settings.prompt_overrides.load()
    out = []
    for qt, cfg in eff.items():
        # «Innebygd» covers both the compiled templates and the ones moved here,
        # since they behave the same: offered as standard, and read-only.
        builtin = qt in QUERY_TYPES or bool(cfg.get("builtin"))
        out.append({
            "key":              qt,
            "custom":           bool(cfg.get("custom")),
            "builtin":          builtin,
            "editable":         not builtin,
            # A built-in edited before they were locked can still be put back to
            # the text the code ships with.
            "has_override":     bool(overrides.get(qt)),
            "label":            cfg.get("label") or "",
            "description":      cfg.get("description") or "",
            "default_question": cfg.get("default_question") or "",
            "extract_system":   cfg.get("extract_system") or "",
            "aggregate_system": cfg.get("aggregate_system") or "",
            # A wizard-built type is reopened in the wizard, not in the text
            # boxes — the panel needs to know which it is before you click.
            "structured":       bool(cfg.get("structured")),
            "wizard":           cfg.get("wizard") or None,
        })
    # Standard templates first, then the ones still being worked on.
    out.sort(key=lambda r: (r["editable"], r["key"]))
    return jsonify({"query_types": out})


@bp.post("/admin/query-types/suggest")
async def admin_suggest_query_type():
    """Draft both instructions from a name and a description, so a template can
    be started from what it should find rather than from a blank box."""
    body = await request.get_json(force=True) or {}
    label = (body.get("label") or "").strip()
    description = (body.get("description") or "").strip()
    if not description:
        return jsonify({"error": "Skriv en beskrivelse først — den er grunnlaget for forslaget."}), 400

    loop = asyncio.get_event_loop()
    try:
        out = await loop.run_in_executor(None, suggest_query_type,
                                         state.current().llm.extract, label, description)
    except Exception as e:
        logging.warning("Prompt suggestion failed for %r: %s", label, e, exc_info=True)
        return jsonify({"error": "Kunne ikke foreslå instruksjoner."}), 502
    return jsonify({"ok": True, **out})


@bp.post("/admin/query-types/compose")
async def admin_compose_query_type():
    """Write the four prompts from the wizard's answers, without saving anything.

    The wizard shows the result before you commit to it: the text here is the
    text a save would store, so what you approve is what runs."""
    body = await request.get_json(force=True) or {}
    try:
        spec = clean_wizard_spec(body.get("wizard") or body)
        prompts = compose_wizard_prompts(spec)
        check_aggregate_prompt(prompts["aggregate_system"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, **prompts})


@bp.post("/admin/query-types")
async def admin_create_query_type():
    """Create an analysetype. `wizard` builds a structured one from the veiviser's
    answers; `copy_from` seeds the prompts from an existing type, so a new one can
    start from something that already works."""
    body = await request.get_json(force=True) or {}
    try:
        key = safe_qt_key((body.get("key") or "").strip().lower())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    with settings.custom_query_types.lock:
        custom = settings.custom_query_types.load()
        if key in custom:
            return jsonify({"error": f"Analysetypen «{key}» finnes allerede."}), 409

        cfg = {}
        source = (body.get("copy_from") or "").strip()
        if source:
            base = effective_query_types().get(source)
            if not base:
                return jsonify({"error": f"Ukjent analysetype å kopiere fra: {source}"}), 400
            for f in CUSTOM_QT_TEXT_FIELDS:
                cfg[f] = base.get(f) or ""
            # Copying a structured type copies its shape too, or the new one
            # would ask for JSON that nothing knows how to read back.
            for f in CUSTOM_QT_SPEC_FIELDS:
                if base.get(f) not in (None, ""):
                    cfg[f] = base[f]

        for f in CUSTOM_QT_TEXT_FIELDS:
            v = body.get(f)
            if isinstance(v, str) and v.strip():
                cfg[f] = v

        # The wizard writes the prompts and the shape together, and it goes last:
        # its answers are the source, so the text composed from them wins over a
        # copied prompt or a stale preview sent back with the form.
        if body.get("wizard"):
            try:
                cfg.update(wizard_config(clean_wizard_spec(body["wizard"])))
            except ValueError as e:
                return jsonify({"error": str(e)}), 400

        missing = [f for f in CUSTOM_QT_REQUIRED if not (cfg.get(f) or "").strip()]
        if missing:
            return jsonify({"error": f"Mangler: {', '.join(missing)}"}), 400
        try:
            check_aggregate_prompt(cfg.get("aggregate_system"))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        # The data templates are plumbing, not instruction — fall back to the
        # free analysis ones so a new type never ships without placeholders.
        for f in ("extract_prompt", "aggregate_prompt"):
            if not (cfg.get(f) or "").strip():
                cfg[f] = QUERY_TYPES["free"][f]

        custom[key] = cfg
        settings.custom_query_types.save(custom)

    return jsonify({"ok": True, "key": key, "query_type": cfg})


@bp.put("/admin/query-types/<qt>")
async def admin_update_query_type(qt):
    """Save an edited analysemal. Only a template made here can be written — a
    built-in is part of the product, and is read-only."""
    locked = query_type_locked(qt)
    if locked:
        return jsonify({"error": locked}), 403

    body = await request.get_json(force=True) or {}

    with settings.custom_query_types.lock:
        custom = settings.custom_query_types.load()
        if qt not in custom:
            return jsonify({"error": f"Unknown query_type: {qt}"}), 404
        cfg = dict(custom[qt])
        for f in CUSTOM_QT_TEXT_FIELDS:
            v = body.get(f)
            if isinstance(v, str):
                cfg[f] = v
        # Reopened in the wizard: the answers are the source, so both the
        # prompts and the JSON shape are rewritten from them.
        if body.get("wizard"):
            try:
                cfg.update(wizard_config(clean_wizard_spec(body["wizard"])))
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
        missing = [f for f in CUSTOM_QT_REQUIRED if not (cfg.get(f) or "").strip()]
        if missing:
            return jsonify({"error": f"Mangler: {', '.join(missing)}"}), 400
        try:
            check_aggregate_prompt(cfg.get("aggregate_system"))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        custom[qt] = cfg
        settings.custom_query_types.save(custom)
    return jsonify({"ok": True, "query_type": qt, "effective": effective_cfg(qt)})


@bp.post("/admin/query-types/<qt>/builtin")
async def admin_set_query_type_builtin(qt):
    """Move a template into the standard set, or back out of it.

    An innebygd template is offered like the compiled ones and is read-only, so
    what a team relies on stops moving. The move back is the only way to edit it
    again — nothing here is one-way.
    """
    body = await request.get_json(force=True) or {}
    want = bool(body.get("builtin", True))

    if qt in QUERY_TYPES:
        return jsonify({"error": f"«{qt}» er allerede en innebygd analysemal."}), 400

    with settings.custom_query_types.lock:
        custom = settings.custom_query_types.load()
        if qt not in custom:
            return jsonify({"error": f"Ukjent analysemal: {qt}"}), 404
        cfg = dict(custom[qt])
        if want:
            cfg["builtin"] = True
        else:
            cfg.pop("builtin", None)
        custom[qt] = cfg
        settings.custom_query_types.save(custom)

    return jsonify({"ok": True, "query_type": qt, "builtin": want})


@bp.delete("/admin/query-types/<qt>")
async def admin_reset_query_type(qt):
    """Delete a template made here, or clear an older edit of a built-in.

    A built-in has the shipped text to fall back to, so this restores it. One
    moved to «innebygd» has no such default and is locked: move it back first."""
    if qt not in QUERY_TYPES:
        locked = query_type_locked(qt)
        if locked:
            return jsonify({"error": locked}), 403
        # Custom types have no default to fall back to — deleting means removing.
        with settings.custom_query_types.lock:
            custom = settings.custom_query_types.load()
            if qt not in custom:
                return jsonify({"error": f"Unknown query_type: {qt}"}), 404
            custom.pop(qt, None)
            settings.custom_query_types.save(custom)
        # Drop it from any index that pinned it, or those indexes would offer a
        # type that no longer exists.
        with settings.index_query_types.lock:
            qt_map = settings.index_query_types.load()
            changed = False
            for name, keys in list(qt_map.items()):
                if qt in (keys or []):
                    qt_map[name] = [k for k in keys if k != qt]
                    changed = True
            if changed:
                settings.index_query_types.save(qt_map)
        return jsonify({"ok": True, "query_type": qt, "deleted": True})
    with settings.prompt_overrides.lock:
        data = settings.prompt_overrides.load()
        existed = data.pop(qt, None) is not None
        settings.prompt_overrides.save(data)
    return jsonify({"ok": True, "query_type": qt, "reset": existed, "effective": effective_cfg(qt)})
