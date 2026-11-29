import pytest

import moonshine_voice.download_file as download_file_mod


class _FakeResponse:
    status_code = 200
    headers = {"Content-Length": "5"}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=8192):
        yield b"fresh"


class _FakeRequests:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def get(self, url, **kwargs):
        self.calls += 1
        return self.response


class _NoopLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_cached_file_with_wrong_crc32c_is_redownloaded(monkeypatch, tmp_path):
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"corrupt")
    requests = _FakeRequests(_FakeResponse())
    monkeypatch.setattr(download_file_mod, "crc32c_file", lambda path: "wrong")
    monkeypatch.setattr(download_file_mod, "requests", requests)
    monkeypatch.setattr(download_file_mod, "tqdm", lambda **kwargs: None)
    monkeypatch.setattr(download_file_mod, "FileLock", lambda path: _NoopLock())

    with pytest.raises(ValueError, match="CRC32C mismatch"):
        download_file_mod.download_file(
            "https://example.test/model.bin",
            dest,
            expected_crc32c="right",
            show_progress=False,
        )

    assert requests.calls == 1
