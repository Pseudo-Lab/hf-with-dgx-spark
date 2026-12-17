"""Offline checks for the warp-index comparison and event order."""

import pytest

import draft_index_check as check


def test_equal():
    check.same(["f" * 64] * 4, 4)
    for bad in (["e" * 64, "f" * 64], ["a", "a"], ["f" * 64]):
        with pytest.raises(ValueError):
            check.same(bad, 2)


@pytest.mark.parametrize("n", [1, 12])
def test_order(n):
    rows = [[arm, i, 1.0] for arm, i in check.schedule(n)]
    assert check.measurements(rows, n) == dict.fromkeys(check.TIMERS, 1.0)
    half = len(check.TIMERS)
    for offset in range(0, len(rows), 2 * half):
        group = rows[offset : offset + 2 * half]
        assert group[:half] == group[half:][::-1]
        assert len({sample for _, sample, _ in group}) == 1
    with pytest.raises(ValueError):
        check.measurements(rows[:-1], n)
    for i, v in enumerate(("other", 0, float("inf"))):
        updated = rows[0].copy()
        updated[i] = v
        with pytest.raises(ValueError):
            check.measurements([updated] + rows[1:], n)


def test_trace():
    assert check.launches("base") == ["input256", "rank256_1"] * 17
    assert check.launches("both")[:2] == ["input_tile", "rank_tile"]
    assert check.launches("indices")[2:8] == check.launches("both")[2:8]
    assert len(check.launches("both")) == 17 * 8
    with pytest.raises(ValueError):
        check.launches("typo")


@pytest.mark.parametrize("prefix", check.PREFIXES)
def test_measurement(prefix):
    v = check.common.source.layout(prefix)
    key = "e" * 64
    data = {
        "prefix": prefix,
        "rows": v["rows"],
        "map": v["map_sha256"],
        "bytes": v["projection_bytes"],
        "weights": key,
        "activations": key,
        "winners": [key] * 3,
        "scores": [key] * 3,
        "flush_bytes": check.COLD * 4,
        "cases": [
            {"case": i, "data": key, "indices": [key] * 4} for i in range(check.CASES)
        ],
        "repeated": [[name, i, 3.0] for name, i in check.schedule(12)],
        "independent": [[name, i, 5.0] for name, i in check.schedule(1)],
    }
    assert check.component(data, prefix)["indices"] == 5120
    for bad in (
        {"bytes": 1},
        {"rows": v["rows"] - 32},
        {"winners": [key, key, "f" * 64]},
        {"cases": data["cases"][:-1]},
        {"flush_bytes": check.COLD},
    ):
        with pytest.raises(ValueError):
            check.component(data | bad, prefix)
