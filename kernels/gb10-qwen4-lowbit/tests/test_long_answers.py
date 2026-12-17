"""Independent validation failures for the full-answer comparison."""

from copy import deepcopy

import pytest

import long_answers_check as c


def demo():
    proof = {
        "tokens": 3,
        "output": "a" * 64,
        "cache": {"sample": 1},
        "logits": "b" * 64,
    }
    key = c.BIG
    sample = {
        "tokens": 3,
        "first_ns": 5,
        "last_ns": 7,
        "total_ns": 9,
        "events": [[1, 1, 1, 0]],
        "series_blocks": 0,
        "wide_projected": 0,
        "output": proof["output"],
        "cache": c.ev.fingerprint(proof["cache"]),
    }
    runs = [
        {"arm": arm, "calls": c.expected(key, arm), "sample": deepcopy(sample)}
        for arm in c.ORDER
    ]
    data = {
        "input": c.text.metadata(c.CAP)["table"],
        "proof": {
            k: {"output": deepcopy(proof), "calls": c.expected(key, k)} for k in "AB"
        },
        "runs": runs,
    }
    return key, data, proof


def test_long_answer():
    checked = c.pair(*demo())
    assert checked["total"]["wins"] == 0
    assert checked["total"]["ratio"] == 1
    assert checked["first"]["sums"] == [20e-6] * 2
    assert checked["decode"]["sums"] == [8e-6] * 2
    assert c.expected("4096-table", "B")["qsa"] == {}
    assert c.expected("8192-table", "B")["qsa"] == {"attend_sparse": 10}
    assert c.expected(c.BIG, "B")["join"]["consumed"] == 79


@pytest.mark.parametrize(
    "violation",
    [
        lambda t: t["proof"]["B"]["output"].update(logits="f" * 64),
        lambda t: t["runs"].pop(),
        lambda t: t["runs"][2]["sample"].update(cache="0" * 64),
        lambda t: t["runs"][3]["sample"].update(events=[[2, 1, 1, 0]]),
        lambda t: t["runs"][4]["calls"].update(qsa={}),
        lambda t: t["runs"][5]["sample"].update(first_ns=7),
        lambda t: t["runs"][5].update(arm="B"),
        lambda t: t["runs"][1]["calls"]["join"].update(consumed=78),
    ],
)
def test_reject(violation):
    key, d, proof = demo()
    violation(d)
    with pytest.raises(ValueError):
        c.pair(key, d, proof)
