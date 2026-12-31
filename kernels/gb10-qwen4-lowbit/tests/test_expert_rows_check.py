"""Reject altered case shapes, timing order and partially checked cache state."""

from copy import deepcopy

import pytest

import evidence as ev
import expert_rows_check as c


def counters(name, n=8192):
    rows = 40 * (n - 7 if name == "shorter" else n)
    hit = (
        rows if name == "same" else 0 if name in {"anchor", "unrelated"} else rows // 2
    )
    tasks = 0 if name == "unrelated" else 9000
    return {
        "rows": rows,
        "hits": hit,
        "jobs": tasks,
        "kept": tasks * (rows - hit) // rows,
        "bypassed": name == "unrelated",
        "anchor_bytes": c.memory(n),
        "routes": (rows - hit) * 8,
    }


@pytest.mark.parametrize("name", c.CASES)
def test_stats(name):
    s = counters(name)
    c.stats(s, 8192, name)
    for field, value in {
        "rows": 2,
        "hits": True,
        "anchor_bytes": 0,
        "routes": -1,
        "kept": s["jobs"] + 1,
        "bypassed": not s["bypassed"],
    }.items():
        with pytest.raises(ValueError):
            c.stats({**s, field: value}, 8192, name)


def test_input_edits():
    items = {
        "anchor": [0, 2, 5],
        "alias": [0, 2, 5],
        "smaller": [0, 2],
        "end": [0, 2, 6],
        "different": [4, 2, 5],
    }
    tags = c.fmt_ids(items)
    assert [v[1] for v in tags.values()] == [3, 3, 2, 2, 0]
    assert tags["anchor"] == tags["alias"]
    assert tags["anchor"][2] != tags["end"][2]


def test_exact_bytes():
    assert c.memory(30720) == 30720 * (40 * (8192 + 64) + 8)
    assert c.memory(32768) < 11 * 2**30


def sample(monkeypatch):
    inputs = {k: [8192 - 7 * (k == "shorter"), 0, k] for k in c.CASES}
    key = "8192-1"
    monkeypatch.setitem(c.INPUTS, key, ev.fingerprint(inputs))
    monkeypatch.setattr(ev, "cache_size", lambda x, n: n)
    data = {"inputs": inputs, "passes": []}
    for i, arm in enumerate(c.ORDER):
        rows = []
        for name in c.order(i):
            p = {
                "ids": "5" * 64,
                "scores": "1" * 64,
                "cache": {},
                "shape": [16, ev.V],
                "logits": ev.fingerprint("anchor" if name == "same" else name),
            }
            t = 2 if arm == "A" else (3 if name == "anchor" else 1)
            rows.append(
                {
                    "case": name,
                    "reuse": None if arm == "A" else counters(name),
                    "first_ns": t * 10**6,
                    "total_ns": (t + 1) * 10**6,
                    "peak": 64 * 2**30,
                    "proof": p,
                }
            )
        data["passes"].append({"arm": arm, "records": rows})
    return key, data


def test_abba(monkeypatch):
    key, data = sample(monkeypatch)
    result = c.family(key, data)
    assert result["cases"]["tail1"]["ordered_first_pct"] == [100, 100]
    assert result["edits"]["wall_ms"] == {"A": 12, "B": 10}
    assert result["pair"]["gain_pct"] == 0
    assert result["ids"] == 96 and result["logits"] == 96 * ev.V
    assert result["cache"] == 6 * (8192 + 15) - 7
    assert result["cases"]["unrelated"]["bypassed"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("case", "same"),
        ("first_ns", -1),
        ("total_ns", 1),
        ("peak", 20),
        ("reuse", None),
    ],
)
def test_reject_timer(monkeypatch, name, value):
    key, data = sample(monkeypatch)
    data["passes"][1]["records"][0][name] = value
    with pytest.raises(ValueError):
        c.family(key, data)


@pytest.mark.parametrize("name", ["ids", "logits", "scores", "cache", "shape"])
def test_proof_changes(monkeypatch, name):
    key, data = sample(monkeypatch)
    data["passes"][2]["records"][1]["proof"][name] = "3" * 64
    with pytest.raises(ValueError, match="Changed output"):
        c.family(key, data)


def test_aggregate_mutations(monkeypatch):
    key, data = sample(monkeypatch)
    for path, value in [
        (["passes", 0, "arm"], "B"),
        (["inputs", "tail16", 0], 8191),
        (["passes", 0, "records", 0, "reuse"], counters("anchor")),
        (["passes", 2, "records", 5, "reuse", "kept"], 1),
        (["passes", 1, "records", 2, "proof", "scores"], "0" * 64),
    ]:
        mutated = deepcopy(data)
        cursor = mutated
        for k in path[:-1]:
            cursor = cursor[k]
        cursor[path[-1]] = value
        with pytest.raises(ValueError):
            c.family(key, mutated)


def test_native_independent_all_cases(monkeypatch):
    key, data = sample(monkeypatch)
    d = {"profile": "lossless-plus", "families": {key: data}, "build": {}}
    proofs = {
        row["case"]: deepcopy(row["proof"]) for row in data["passes"][0]["records"][:-1]
    }
    ref = {"build": {}, "families": {key: {"inputs": data["inputs"], "proofs": proofs}}}
    c.compare_original(d, ref)
    proofs["shorter"]["cache"]["keys"] = "different"
    with pytest.raises(ValueError, match="Unmatched native"):
        c.compare_original(d, ref)
