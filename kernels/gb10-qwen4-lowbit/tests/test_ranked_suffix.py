"""Use two published short schedules to exercise corruption checks offline."""

import copy
import hashlib

import pytest

import evidence as ev
import ranked_inputs as spec
import ranked_suffix_check as r


def test_inputs():
    for cap, length in spec.LENGTH.items():
        meta = spec.metadata(cap)
        for task, v in meta.items():
            assert v["length"] == length
            assert (
                hashlib.sha256(spec.prompt(cap, task).encode()).hexdigest()
                == v["sha256"]
            )
            assert length + spec.MAXIMUM[task] - 1 <= cap
    assert spec.LENGTH[32768] + spec.MAXIMUM["table"] - 1 == 32768


def test_placement():
    layout = {
        "capacity": 4096,
        "depth": 7,
        "expert_tiles": [8, 32, 32, 32],
        "attn_tiles": [16, 32, 32, 32],
        "mixer": [False, True, True, True],
        "gate_kv": 50,
        "head": 271173632,
        "retained": 3196059648,
        "ranked_eights": 930,
    }
    r.placement(layout, 4096)
    for item, value in (
        ("capacity", 2048),
        ("mixer", [True] * 4),
        ("head", 0),
        ("ranked_eights", 929),
        ("expert_tiles", [8] * 4),
        ("depth", 5),
        ("gate_kv", 49),
    ):
        with pytest.raises(ValueError):
            r.placement({**layout, item: value}, 4096)


def test_schedule(monkeypatch):
    folder = ev.OUT.parent / "dash"
    ref = ev.read(folder / "reference.json")
    old = ev.read(folder / "suffix.json")
    new = ev.read(folder / "quad.json")
    monkeypatch.setitem(spec.MAXIMUM, "table", 256)
    cases = {"table": "ko-table", "explain": "ko-explain"}
    want = {k: ref["proof"]["reference"][name] for k, name in cases.items()}

    def arm(method):
        series = old if method == "mtp" else new
        part = next(
            v
            for v in series["runs"]
            if v["method"] == ("mtp" if method == "mtp" else "quad")
        )
        rows = {k: copy.deepcopy(part["samples"][name]) for k, name in cases.items()}
        if method == "mixer":
            for row in rows.values():
                row["wide_projected"] = sum(
                    k + 1 for _, k, _, _ in row["events"] if k >= 15
                )
        return {"method": method, "samples": rows}

    runs = [arm(k) for k in r.PLAN]
    r.samples(runs, 4096, want, False)
    for path, value in (
        ((0, "method"), "mixer"),
        ((2, "samples", "table", "cache"), "a" * 64),
        ((3, "samples", "explain", "last_ns"), 0),
        ((3, "samples", "table", "output"), "a" * 64),
        ((1, "samples", "table", "wide_projected"), -1),
        ((1, "samples", "table", "series_blocks"), -1),
        ((2, "samples", "table", "events", 1, 0), 128),
    ):
        bad = copy.deepcopy(runs)
        dest = bad
        for k in path[:-1]:
            dest = dest[k]
        dest[path[-1]] = value
        with pytest.raises(ValueError):
            r.samples(bad, 4096, want, False)
