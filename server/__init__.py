"""The query server as a package.

`query_server.py` at the repo root is the entry point hypercorn loads
(`hypercorn query_server:app`); it only calls create_app().

Importing a submodule (server.storage.json_store, server.llm, ...) does not
build the app: create_app is imported from server.app on first call, so the
ingest scripts can use the package without pulling in the routes.
"""


def create_app(app_state=None):
    from server.app import create_app as _create_app
    return _create_app(app_state)
