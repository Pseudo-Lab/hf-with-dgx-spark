"""Preserve source identities across nested kernel packages."""

import hashlib

import pytest

import record


def test_file_map(tmp_path, monkeypatch):
    def empty(paths):
        assert paths == ()
        return {"model": "qwen4", "sources": {}}

    monkeypatch.setattr(record, "environment", empty)
    files = {}
    for name in ("p/block.py", "q/block.py", "block.py"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
        files[name] = path
    d = record.named_environment(files)
    assert d["model"] == "qwen4"
    assert d["sources"] == {
        name: hashlib.sha256(name.encode()).hexdigest() for name in files
    }
    for invalid in ([], {}, set(files)):
        with pytest.raises(ValueError):
            record.named_environment(invalid)
    with pytest.raises(FileNotFoundError):
        record.named_environment({"a": tmp_path / "missing"})
