"""The settings stores: small JSON files edited at runtime and mirrored to blob.

Each store is one dict on disk with its own lock. A handler holds the lock for
the whole read-modify-write (`with store.lock: data = store.load(); ...;
store.save(data)`). The paths come from server.config at call time.
"""
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import azure_blob
from server import config
from server.storage import json_store

# Settings files are mirrored to blob from one background thread, so the
# upload (a network call when blob sync is on) never runs while the caller
# holds the store's lock: event-loop handlers take those locks too. One worker
# keeps the uploads in order; each uploads the file as it is at that moment.
_blob_mirror_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blob-mirror")


def mirror_to_blob(path: str, blob_name: str) -> None:
    if not azure_blob.ENABLED:
        return

    def _upload():
        try:
            if not azure_blob.upload_file(path, blob_name):
                logging.warning("Blob mirror of %s did not upload", blob_name)
        except Exception as e:
            logging.error("Blob mirror of %s failed: %s", blob_name, e, exc_info=True)
    _blob_mirror_executor.submit(_upload)


class SettingsStore:
    """One settings file: `{key: value}` at config.<path_attr>, mirrored to
    blob as config.<blob_attr>."""

    def __init__(self, path_attr: str, blob_attr: str, what: str):
        self._path_attr = path_attr
        self._blob_attr = blob_attr
        self._what = what  # for the log line when the file can't be read
        self.lock = threading.Lock()

    @property
    def path(self) -> str:
        return getattr(config, self._path_attr)

    def load(self) -> dict:
        path = self.path
        if not os.path.isfile(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as e:
            logging.warning("Could not read %s at %s: %s", self._what, path, e)
            return {}

    def save(self, data: dict) -> None:
        path = self.path
        json_store.write_json(path, data)
        mirror_to_blob(path, getattr(config, self._blob_attr))


# Editable per-query-type prompt overrides, {query_type: {field: text}}. Only
# fields that differ from the built-in QUERY_TYPES defaults are kept, so
# deleting an entry resets to default.
prompt_overrides = SettingsStore("PROMPTS_STORE_PATH", "PROMPTS_BLOB_NAME", "prompt overrides")
# Analysetyper defined at runtime rather than compiled in. Stored whole, since
# there is no built-in default for them to override.
custom_query_types = SettingsStore("CUSTOM_QT_STORE_PATH", "CUSTOM_QT_BLOB_NAME", "custom query types")
# Which analysetyper a bank offers, {index_name: [keys]}. A bank without an
# entry falls back to the client's built-in defaults.
index_query_types = SettingsStore("INDEX_QT_STORE_PATH", "INDEX_QT_BLOB_NAME", "index query types")
# The suggestions offered on an empty analysis screen, {index_name: [question]};
# a bank without an entry falls back to the client's generic set.
example_questions = SettingsStore("EXAMPLES_STORE_PATH", "EXAMPLES_BLOB_NAME", "example questions")
# Display names for the banks, {index_name: label}.
bank_labels = SettingsStore("BANK_LABELS_STORE_PATH", "BANK_LABELS_BLOB_NAME", "bank labels")
# Skills, {key: {label, description, prompt, top_k, dialog, banks}}.
skills = SettingsStore("SKILLS_STORE_PATH", "SKILLS_BLOB_NAME", "skills")
