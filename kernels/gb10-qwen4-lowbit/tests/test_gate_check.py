"""Falsify timing, route and weight provenance in synthetic records."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gate_check as g


def group(kind):
    layers, tail = g.SHAPES[kind]
    base = [{"input": "a" * 64, "width": d} for d in g.timing.lanes.WIDTHS]
    route = "b" * 64 if kind == "shared" else None
    cases = [
        {
            **prior,
            "control": "c" * 64,
            "routing": route,
            "runs": {
                k: {"ms": [v] * 12, "output": "c" * 64, "routing": route}
                for k, v in (("prior", 2.0), ("rust", 1.0))
            },
        }
        for prior in base
    ]
    return {
        "kind": kind,
        "layers": list(layers),
        "columns": 1024 + tail,
        "side": 64,
        "bytes": len(layers) * (1024 + tail) * 2048 * 23 // 16 + 64,
        "source": "d" * 64,
        "restored": "d" * 64,
        "cases": cases,
    }, base


@pytest.mark.parametrize("kind", g.SHAPES)
def test_layer_schedule(kind):
    record, base = group(kind)
    rows = list(g.validate(record, kind, base))
    assert len(rows) == 16 and rows[-1][-1] == 12 and rows[-1][-4] == 2
    assert rows[-1][3] == (1024 if kind == "shared" else 0)
    for k in ("bytes", "side", "columns", "layers", "restored"):
        with pytest.raises(ValueError):
            list(g.validate(record | {k: 0}, kind, base))


@pytest.mark.parametrize("kind", g.SHAPES)
@pytest.mark.parametrize("k", ["input", "width", "routing", "output", "ms"])
def test_corrupt_projection(kind, k):
    record, base = group(kind)
    row = record["cases"][7]
    if k in ("width", "input"):
        row[k] = "0" * 64
    elif k == "ms":
        row["runs"]["prior"][k] = [float("inf")] * 12
    else:
        row["runs"]["rust"][k] = "0" * 64
    with pytest.raises(ValueError):
        list(g.validate(record, kind, base))


def test_sustained_units():
    sample, base = group("shared")
    short = list(g.validate(sample, "shared", base))
    for case in sample["cases"]:
        for run in case["runs"].values():
            run["ms"] = [x * 8 for x in run["ms"]]
    long = list(g.validate(sample, "shared", base, replays=g.STEADY_REPLAYS))
    assert long == short


@pytest.mark.parametrize(
    "key", ["control", "input", "routing", "source", "side", "warm_pairs", "earlier"]
)
def test_wrong_steady_workload(key):
    from copy import deepcopy

    group_row, _ = group("shared")
    first = {"groups": [group_row], "verified": "0" * 64}
    second = {"groups": [deepcopy(group_row)], "earlier": "0" * 64, "warm_pairs": 256}
    g.same_work(second, first)
    row = second if key in second else second["groups"][0]
    if key not in row:
        row = row["cases"][2]
    row[key] = None
    with pytest.raises(ValueError):
        g.same_work(second, first)
