"""Verify schedule, coverage and rejection of incomplete comparisons."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prompt_check as audit


def row(op):
    keys = {
        "segmented": [],
        "separate": [],
        "fused": ["equations"],
        "rust": ["attend"] if op == "qsa" else ["equations", "solve"],
    }
    elements = (
        3969 * 4096 if op == "qsa" else 32 * 63 * (4 * 8192 + 4096 + 1) + 32 * 128 * 128
    )
    return {
        "operation": op,
        "occurrence": 0,
        "elements": elements,
        "inputs": ["0" * 64] * (4 if op == "qsa" else 5),
        "output": ["1" * 64] * (1 if op == "qsa" else 7),
        "checks": [{"mode": k, "kernels": keys[k]} for k in audit.METHODS[op]],
        "times": [
            {
                "mode": k,
                "kernels": keys[k],
                "ms": 1.0 if k == "rust" else 2.0,
                "extra_bytes": 8 * elements,
            }
            for k in audit.schedule(op)
        ],
    }


@pytest.mark.parametrize("op", ["qsa", "gdn"])
def test_paired_record(op):
    s = row(op)
    out = audit.record(s, 3969, op, 0)
    assert out[-2:] == [2.0, 6]
    assert out[5] == ("" if op == "qsa" else 2.0)
    assert len(s["times"]) == 6 * len(audit.METHODS[op])


@pytest.mark.parametrize("op", ["qsa", "gdn"])
@pytest.mark.parametrize(
    "bad", ["extent", "path", "time", "memory", "order", "missing", "digest"]
)
def test_reject_drift(op, bad):
    s = row(op)
    t = s["times"]
    if bad == "extent":
        s["elements"] -= 1
    elif bad == "path":
        t[0]["kernels"] = ["attend"]
    elif bad == "time":
        t[0]["ms"] = float("nan")
    elif bad == "memory":
        t[0]["extra_bytes"] = s["elements"] - 1
    elif bad == "order":
        t[0], t[1] = t[1], t[0]
    elif bad == "missing":
        t.pop()
    elif bad == "digest":
        s["inputs"][0] = "stale"
    with pytest.raises(ValueError):
        audit.record(s, 3969, op, 0)


def tail_data():
    layer = {"inputs": ["0" * 64, "1" * 64, "2" * 64, "3" * 64]}
    data = {
        "occurrence": 9,
        "capacity": 4096,
        "operations": audit.REPLAYS,
        "hashes": [str(i) * 64 for i in range(5)],
        "selected": [2048] * 8,
        "unsafe": 0,
        "trials": [
            {
                "width": d,
                "events": [
                    {"prior": old, "ms": 0.4 if old else 0.3}
                    for old in audit.timing_order()
                ],
            }
            for d in range(1, 9)
        ],
    }
    return data, layer


def test_tail():
    data, layer = tail_data()
    rows = list(audit.suffix_rows(data, 3969, 9, layer))
    assert len(rows) == 8
    assert rows[-1] == [3969, 4096, 9, 8, 8 * 2048, 0, 50.0, 37.5, 1.333333, 8]


@pytest.mark.parametrize(
    "error",
    ["width", "inputs", "keys", "events", "mask", "duration", "order", "missing"],
)
def test_tail_guard(error):
    data, layer = tail_data()
    trials = data["trials"]
    if error == "width":
        trials[0]["width"] = 0
    elif error == "inputs":
        data["hashes"][0] = ""
    elif error == "keys":
        data["hashes"][1] = "a" * 64
    elif error == "events":
        trials[0]["events"].pop()
    elif error == "mask":
        data["selected"][-1] = 2052
    elif error == "duration":
        trials[3]["events"][4]["ms"] = 0
    elif error == "order":
        trials[1]["events"][3]["prior"] = False
    elif error == "missing":
        trials.pop()
    with pytest.raises(ValueError):
        list(audit.suffix_rows(data, 3969, 9, layer))
