"""Check that conversion measurements cannot silently lose rows or payloads."""

from copy import deepcopy

import pytest

import lut_check as c


def fixture():
    control = {
        "verified": "p4",
        "model_bytes": 28378221816,
        "non_expert": "n",
        "matrices": [
            {"packed": str(i), "values": 1073741824 // (2 + (i % 2) * 2)}
            for i in range(80)
        ],
    }
    data = {
        "control": "p4",
        "order": "ABBA",
        "panel_order": "ABBABAAB",
        "panel": [
            {
                "index": 2 * i + j,
                "samples": [3, 2, 1, 4, 2, 4, 3, 1],
                "packed": "a" * 64,
            }
            for i in c.LAYERS
            for j in (0, 1)
        ],
        "full": [
            {
                "mode": mode,
                "packed": [str(i) for i in range(80)],
                "peak": 35_000_000_000,
                "model_bytes": control["model_bytes"],
                "non_expert": "n",
                "seconds": val,
            }
            for mode, val in zip("ABBA", (9, 4, 6, 11), strict=True)
        ],
    }
    return data, control


def test_payloads(monkeypatch):
    monkeypatch.setattr(c.retrieval_check, "provenance", lambda *a, **kw: None)
    data, ref = fixture()
    stats = c.validate(data, {}, ref, False)
    assert stats["values"] == 32_212_254_720
    assert stats["full_mean"]["speedup"] == 2
    assert stats["pairs"][0]["speedup"] == 2.25
    assert stats["panel_values"] == 100_663_296
    assert stats["sum_of_medians"]["speedup"] == pytest.approx(3.5 / 1.5)
    for key, val in (
        ("seconds", float("nan")),
        ("packed", ["0"] * 80),
        ("mode", "A"),
        ("non_expert", "changed"),
        ("model_bytes", 0),
    ):
        item = deepcopy(data)
        item["full"][1][key] = val
        with pytest.raises(ValueError):
            c.validate(item, {}, ref, False)
    data["panel"].pop()
    with pytest.raises(ValueError):
        c.validate(data, {}, ref, False)
