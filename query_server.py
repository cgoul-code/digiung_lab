"""Entry point for hypercorn: `hypercorn query_server:app`.

The server lives in the `server` package; see server/app.py for create_app().

Run locally:
    hypercorn query_server:app --bind 127.0.0.1:8000
"""
from server import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80)
