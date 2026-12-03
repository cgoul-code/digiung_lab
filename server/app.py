"""The app factory."""
import asyncio
import os
from typing import Optional

from quart import Quart
from quart_cors import cors

from server import config, llm, state
from server.routes import (
    admin_banks,
    admin_entries,
    admin_query_types,
    admin_skills,
    aggregate,
    files,
    history,
    public,
    query,
    reindex,
    skills,
)

BLUEPRINTS = (
    public, history, query, skills, aggregate, files,
    admin_entries, admin_banks, admin_skills, admin_query_types, reindex,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_app(app_state: Optional[state.AppState] = None) -> Quart:
    """Configure logging and the models, install the app state, and build the
    Quart app with every blueprint. The indexes load in the background once
    the server is serving."""
    config.configure_logging()
    config.log_config()
    llm.configure_llama_index()
    st = app_state or state.AppState()
    # Fail at startup, as the old module-level models did, not on first use.
    st.llm.ensure()
    st = state.install(st)

    # Named and rooted as the old module-level app was.
    app = Quart("query_server", root_path=REPO_ROOT)
    # Content-Disposition is exposed so the client can read the file name of a
    # report download (cross-origin responses hide it otherwise).
    app = cors(app, allow_origin=config.CORS_ALLOWED_ORIGINS, expose_headers=["Content-Disposition"])
    # Reject oversized request bodies before they're buffered (uploads, JSON).
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    app.extensions["digiung"] = st
    for module in BLUEPRINTS:
        app.register_blueprint(module.bp)

    @app.before_serving
    async def _spawn_loader_after_bind():
        loop = asyncio.get_event_loop()
        loop.create_task(st.indexes.load_all_guarded())
        print("[server] Server is live. Indexes loading in background...", flush=True)

    return app
