"""Require the observed split-byte match and reject duplicate page candidates."""

import pytest

import expert_origin_check as check


@pytest.mark.parametrize(
    "field", ["page", "matrix", "word", "split", "source", "hash", "extra", "missing"]
)
def test_offsets(field):
    folder = check.incident.OUT
    d = check.ev.read(folder / "origins.json")
    check.offsets(folder, d)
    split = next(s for s in d["samples"] if s["i"] == 78)
    if field == "page":
        split["lower"][0]["offset"] += 4096
    if field == "matrix":
        split["i"] = 79
    if field == "word":
        split["first"] += 1
    if field == "split":
        split["upper"] = split["lower"]
    if field == "source":
        split["expected"]["key"] += "_x"
    if field == "hash":
        split["observed_sha256"][2] = "a" * 64
    if field == "extra":
        split["private"] = "forbidden"
    if field == "missing":
        d["samples"].pop()
    with pytest.raises(ValueError):
        check.offsets(folder, d)


@pytest.mark.parametrize("off", [0, 2, 720, 4064])
def test_strided_scan(tmp_path, monkeypatch, off):
    # A synthetic file. Do not require O_DIRECT on a pytest temporary directory.
    monkeypatch.setattr(check.os, "O_DIRECT", 0, raising=False)
    monkeypatch.setattr(check.os, "sysconf", lambda name: 4096)
    path = tmp_path / "samples"
    a, b = bytes(range(32)), bytes(range(32, 64))
    raw = bytearray(3 * 4096 + 15)
    raw[off : off + 32] = a
    raw[4096 + off : 4096 + off + 32] = b
    path.write_bytes(raw)
    low = {"file": 0, "offset": off}
    high = {"file": 0, "offset": 4096 + off}
    sample = {"offset": off, "lower": [low], "upper": [high], "full": []}
    f = {"files": [(path.name, len(raw), 0, None)], "samples": [sample]}
    mixed = bytearray(a)
    mixed[1::2] = b[1::2]
    check.scan(tmp_path, f, [mixed])
    sample.update(upper=[low], full=[low])
    check.scan(tmp_path, f, [a])
    raw[8192 + off : 8192 + off + 32] = a
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Repeated"):
        check.scan(tmp_path, f, [a])
