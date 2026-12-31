"""Keep the checkpoint and read-ahead measurement controls distinct."""

import hashlib

import pytest

import gram_pages_check as check
import gram_pages_run as run


def test_new_files_only(tmp_path):
    source = tmp_path / "source"
    data = bytes(range(251)) * 201
    source.write_bytes(data)
    dest = tmp_path / "copy"
    with dest.open("x+b") as f:
        run.copy(source, f, [len(data), hashlib.sha256(data).hexdigest()])
        assert dest.stat().st_ino != source.stat().st_ino
        assert 0 <= run.resident(f) <= (len(data) + 4095) // 4096
        assert run.drop_copies({"file": f}).keys() == {"file"}
        assert dest.read_bytes() == source.read_bytes() == data
        (tmp_path / "alias").hardlink_to(dest)
        with pytest.raises(ValueError, match="single owner"):
            run.drop_copies({"file": f})
    with (
        (tmp_path / "broken").open("x+b") as f,
        pytest.raises(ValueError, match="Snapshot"),
    ):
        run.copy(source, f, [len(data), "0" * 64])


def test_files_and_coverage():
    assert len(check.FILES) == 11
    assert sum(x[0] for x in check.FILES.values()) == 42058742736
    bad = next(iter(check.FILES))
    state = {
        "slot": 1,
        "page": 4096,
        "files": check.FILES,
        "resident": dict.fromkeys(check.FILES, 0),
    }
    check.private_files(state, 1)
    for row in [
        dict(state, slot=0),
        dict(state, page=65536),
        dict(state, files={}),
        dict(state, resident={}),
        dict(state, resident={**state["resident"], bad: 1}),
    ]:
        with pytest.raises(ValueError, match="non-resident"):
            check.private_files(row, 1)
    assert check.options(0) == check.options(1) == check.options(2) == check.options(3)
    assert check.options(0)["mapped_grams"]


def test_allow_every_page_only(monkeypatch):
    monkeypatch.setattr(check.prior, "validate", lambda *_: {})
    zero = {"major": 0, "read_bytes": 0}
    private = {
        "slot": 1,
        "page": 4096,
        "files": check.FILES,
        "resident": dict.fromkeys(check.FILES, 0),
    }
    d = {
        "hints": True,
        "private": private,
        "timing": {"prepared": zero},
        "cases": [
            {
                "pages": {"lookups": 1, "pages": int(key), "advised": int(key)},
                "case": key,
                "first_ns": 1,
                "total_ns": 2,
                "host": zero,
            }
            for key in check.prior.KEYS * 2
        ],
    }
    assert check.audit(d, 1, None, False)["first_sum_s"] == 3e-9
    d["cases"][0]["pages"]["advised"] -= 1
    with pytest.raises(ValueError, match="Not all"):
        check.audit(d, 1, None, False)
    d["cases"][0]["pages"]["pages"] -= 1
    with pytest.raises(ValueError, match="Different page count"):
        check.audit(d, 1, None, False)
    d.update(hints=False, private=dict(private, slot=0))
    with pytest.raises(ValueError, match="Unexpected read-ahead"):
        check.audit(d, 0, None, False)
