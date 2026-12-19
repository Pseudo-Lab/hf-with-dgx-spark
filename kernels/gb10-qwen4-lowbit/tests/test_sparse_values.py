"""Disallow accidental fallback, incomplete masks and stale SDPA traces."""

from types import SimpleNamespace

import pytest
import sparse_values_check as check
import sparse_values_run as runner
import torch


def test_missing_option(kernel):
    import generate

    with pytest.raises(ValueError, match="requires --pipelined-qsa"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(engine="stream", sparse_values=True),
        )


@pytest.mark.parametrize("n", [2049, 4096, 8185, 16384, 30713, 30720])
def test_counts(n):
    k = (n + 127) // 128
    tiles = 2 * k * (k + 1)
    inside = tiles - 4 * k - 4
    x = torch.zeros(n, k, dtype=torch.int32, device="cpu")
    assert runner.panels(x) == [tiles, 4 * tiles, inside]
    x[0, 1] = 1
    assert runner.panels(x) == [tiles, 4 * tiles, inside]
    x[-1, -2] = 1 << 24
    assert runner.panels(x) == [tiles, 4 * tiles - 1, inside - 1]
    x[-1, -2] = -1
    assert runner.panels(x) == [tiles, 4 * tiles - 4, inside - 1]


@pytest.mark.parametrize(
    "bad",
    [
        [2112, -1, 0],
        [2112, 3, 1],
        [2112, 8448, 1981],
        [2111, 0, 0],
        [2112, 8449, 0],
        [2112, True, 0],
    ],
)
def test_bad_counts(bad):
    with pytest.raises(ValueError):
        check.panels(4096, bad)


@pytest.mark.parametrize(
    "bad",
    ["qsa", "scan", "join", "fusion", "digest", "layer", "input", "proof", "time"],
)
def test_verdict(bad, monkeypatch):
    monkeypatch.setattr(check.prior, "proof", lambda x, n: 42)
    ops = {}
    refs = {}
    for i in check.LAYERS:
        refs[str(i)] = f"{i:064x}"
        ops[str(i)] = {
            "bits": dict.fromkeys(("A", "B", "sdpa"), refs[str(i)]),
            "operands": dict.fromkeys(("query", "key", "value", "mask"), refs[str(i)]),
            "elements": 4096 * 4096,
            "ms": [1.0] * len(check.MICRO),
            "order": check.MICRO,
            "panels": [2112, 123, 20],
        }
    data = {
        "input": check.scans.INPUTS["4096"],
        "operators": ops,
        "runs": [
            {
                "case": "4096",
                "arm": x,
                "reuse": None,
                "proof": {"test": 11},
                "calls": check.calls(x),
                "first_ns": 9 if x == "B" else 10,
                "total_ns": 12,
                "peak": 21,
            }
            for x in check.ORDER
        ],
    }
    ctrl = {"input": data["input"], "sdpa": refs, "proof": {"test": 11}}
    actual = check.trial("4096", data, ctrl)
    assert actual["first_ms"]["wins"] == 4 and actual["panels"] == [21120, 1230, 200]
    row = data["runs"][1]
    if bad == "digest":
        refs["39"] = "f" * 64
    elif bad == "layer":
        del ops["11"]
    elif bad == "input":
        data["input"] = []
    elif bad == "proof":
        row["proof"]["test"] = 12
    elif bad == "time":
        row["total_ns"] = 1
    else:
        row["calls"][bad] = {}
    with pytest.raises(ValueError):
        check.trial("4096", data, ctrl)
