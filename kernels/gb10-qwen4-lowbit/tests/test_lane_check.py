"""Deliberately perturb paired projection records without requiring a GPU."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lane_check as c


def record():
    name = "in_proj_z"
    count = len(c.LAYERS)
    m, k = c.SHAPES[name]
    return {
        "name": name,
        "bits": 8,
        "source": [f"{n:064x}" for n in c.LAYERS],
        "restored": "8" * 64,
        "bytes": m * k * count * 65 // 64,
        "cases": [
            {
                "width": i,
                "kernel": c.impl(8, k, i),
                "input": "a" * 64,
                "control": "f" * 64,
                "runs": {
                    name: {"ms": [3.0 - j] * c.ROUNDS, "output": "f" * 64}
                    for j, name in enumerate(c.PATHS)
                },
            }
            for i in c.WIDTHS
        ],
    }


def test_pair_order():
    rows = c.rows(record())
    assert rows[0] == [
        "in_proj_z",
        8,
        1,
        "prior",
        8 * 4096,
        93.75,
        62.5,
        31.25,
        2.0,
        2.0,
        2.0,
        12,
    ]
    assert rows[-1][4] == 16 * 8 * 4096


@pytest.mark.parametrize(
    "change", ("size", "layers", "omit", "timing", "bits", "count", "output", "kernel")
)
def test_reject_bad_data(change):
    d = record()
    v = d["cases"][1]["runs"]["candidate"]
    if change == "kernel":
        d["cases"][-1]["kernel"] = "prior"
    elif change == "size":
        d["bytes"] -= 2
    elif change == "layers":
        d["source"][0] = d["source"][1]
    elif change == "omit":
        d["cases"].pop()
    elif change == "timing":
        v["ms"][1] = float("inf")
    elif change == "bits":
        v["output"] = "e" * 64
    elif change == "count":
        v["ms"].pop()
    else:
        d["cases"][1]["control"] = "0" * 64
    with pytest.raises(ValueError):
        c.rows(d)
