"""azure_blob writes and uploads with a fake container client (no Azure)."""
import os
import threading

import azure_blob


class FakeBlob:
    def __init__(self, data):
        self.data = data

    def readall(self):
        return self.data


class FakeContainer:
    def __init__(self, blobs):
        self.blobs = dict(blobs)
        self.uploaded = {}

    def download_blob(self, name):
        return FakeBlob(self.blobs[name])

    def list_blobs(self, name_starts_with=""):
        return [type("B", (), {"name": n}) for n in self.blobs if n.startswith(name_starts_with)]

    def get_blob_client(self, name):
        container = self

        class Client:
            def upload_blob(self, data, overwrite=False):
                container.uploaded[name] = data.read()
        return Client()


def test_download_file_replaces_atomically(tmp_path, monkeypatch):
    """A reader of the live store must never see it truncated (review #2):
    the download goes to a temp file that replaces the old one."""
    target = tmp_path / "document_store.json"
    target.write_text('{"gammel": []}')
    old_inode = os.stat(target).st_ino
    monkeypatch.setattr(azure_blob, "_container_client",
                        lambda: FakeContainer({"document_store.json": b'{"ny": []}'}))
    seen = []
    real_open = open

    def watching_open(path, mode="r", *a, **k):
        if os.fspath(path) == str(target) and "w" in mode:
            seen.append("in-place write")
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", watching_open)
    assert azure_blob.download_file("document_store.json", str(target))
    assert target.read_text() == '{"ny": []}'
    assert os.stat(target).st_ino != old_inode and seen == []
    assert os.listdir(tmp_path) == ["document_store.json"]


def test_download_prefix_is_atomic_too(tmp_path, monkeypatch):
    monkeypatch.setattr(azure_blob, "_container_client",
                        lambda: FakeContainer({"data/b/x.pdf": b"%PDF", "data/b/sub/y.pdf": b"%PDF2"}))
    assert azure_blob.download_prefix("data/b/", str(tmp_path / "b")) == 2
    assert (tmp_path / "b" / "sub" / "y.pdf").read_bytes() == b"%PDF2"


def test_upload_dir_skips_temp_files_and_vanished_files(tmp_path, monkeypatch):
    (tmp_path / "docstore.json").write_text("{}")
    (tmp_path / "_ingested_docs.json.abc.tmp").write_text("[]")
    gone = tmp_path / "vector_store.json"
    gone.write_text("{}")
    container = FakeContainer({})
    monkeypatch.setattr(azure_blob, "_container_client", lambda: container)
    real_open = open
    lock = threading.Lock()

    def open_after_rename(path, mode="r", *a, **k):
        with lock:
            if os.fspath(path) == str(gone) and gone.exists():
                gone.unlink()  # renamed away between the walk and the open
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", open_after_rename)
    assert azure_blob.upload_dir(str(tmp_path), "bank") == 1
    assert list(container.uploaded) == ["bank/docstore.json"]
