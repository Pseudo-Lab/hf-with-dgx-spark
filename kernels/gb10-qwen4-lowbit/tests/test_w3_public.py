"""Corrupt public proof records independently from timing and placement."""

from copy import deepcopy

import pytest

import w3_public_check as w


def cases():
    trace = w.ev.read(w.ev.OUT / "reference.json")["traces"]["short"]
    # 15 full eight-token blocks and one seven-token tail.
    shared = {
        "tag": "example",
        "ids_sha256": w.ev.CASES["short"][1],
        "output_sha256": w.ev.fingerprint(trace["output"]),
        "output_tokens": 128,
        "stop": "length",
        "single_steps": 0,
        "checked": [[7, 7, 15], [6, 6, 1]],
        "drafted": [[7, 7, 15], [6, 6, 1]],
        "matched": [0] * 6 + [1, 15],
    }
    full = {**shared, "logits": trace["raw_sha256"], "state": trace["cache"]}
    clock = {**shared, "prompt_tokens": w.ev.CASES["short"][0]}
    return [deepcopy(full) for _ in range(24)], [deepcopy(clock) for _ in range(24)]


@pytest.mark.parametrize("key", w.COLUMNS)
def test_match(key):
    full, clocks = cases()
    stats = w.crosscheck(full, clocks)
    assert stats["accepted"] == 111 * 24
    clocks[-1][key] = None
    with pytest.raises(ValueError):
        w.crosscheck(full, clocks)


def test_truncation():
    for field in ("keys", "recurrent", "tail"):
        full, clocks = cases()
        full[-1]["state"][field]["elements"] -= 1
        with pytest.raises(ValueError):
            w.crosscheck(full, clocks)
    full, clocks = cases()
    with pytest.raises(ValueError):
        w.crosscheck(full[:-1], clocks[:-1])
    full[-1]["logits"] = "bad"
    with pytest.raises(ValueError):
        w.crosscheck(full, clocks)
