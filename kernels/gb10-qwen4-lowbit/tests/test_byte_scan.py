"""Cover the development grid and regenerate the fixed launch choices."""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import byte_scan as scan


def make(k, n):
    return {
        "k": k,
        "n": n,
        "layers": 30 if k == 2048 else 40,
        "sha": ["b" * 64] * (60 if k == 2048 else 40),
        "order": scan.ev.fingerprint(scan.order(k, n)),
        "us": {key: [float(1 + i)] * 8 for i, key in enumerate(scan.grid(k, n))},
    }


def test_complete_grid():
    assert len(list(scan.variants())) == 60
    jobs = 0
    for k in (2048, 4096):
        for n in range(1, 9):
            row = make(k, n)
            order = scan.order(k, n)
            assert order == order[::-1] and all(order.count(a) == 8 for a in row["us"])
            summary = scan.moments(row, k, n)
            assert summary["raw"]["name"] == f"byte_raw1_{k}_{n}_1"
            assert summary["raw"]["width"] == n and summary["raw"]["us"] == 3
            jobs += summary["projections"]
    assert jobs == 368


@pytest.mark.parametrize(
    "field", ("order", "negative", "incomplete", "collapsed", "missing", "hash")
)
def test_missing(field):
    d = make(2048, 8)
    if field == "order":
        d["order"] = scan.ev.fingerprint(scan.order(2048, 7))
    if field == "negative":
        d["us"]["lane"][0] = -2.0
    if field == "incomplete":
        d["us"]["signed"].pop()
    if field == "collapsed":
        d["layers"] = 1
    if field == "missing":
        d["us"].pop("byte_raw1_2048_8_8")
    if field == "hash":
        d["sha"].pop()
    with pytest.raises(ValueError):
        scan.moments(d, 2048, 8)


def test_pick_matches_code(kernel):
    path = scan.OUT / "plans.json"
    if not path.exists():
        pytest.skip("Requires the archived development measurements")
    plans = importlib.import_module(kernel.__name__ + ".byteproj").PLANS
    selected = scan.ev.read(path)
    for (k, n), cfg in plans.items():
        pick = selected[f"{k}-{n}"]["raw"]
        assert cfg == (pick["width"], pick["pack"], pick["warps"])
