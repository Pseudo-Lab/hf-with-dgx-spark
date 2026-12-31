"""Keep score, proposal and target evidence paired across the public workload."""

from copy import deepcopy

import pytest

import draft_public_check as check


def make():
    fields = {
        "tag": "c1r1n0",
        "ids_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "prompt_tokens": 20,
        "kind": "code",
    }
    proof = {"tokens": 3, "output": "c" * 64, "cache": {"part": "d" * 64}, "eos": True}
    timed = {
        "output": "c" * 64,
        "tokens": 3,
        "cache": check.ev.fingerprint(proof["cache"]),
        "tag": fields["tag"],
        "first_ns": 100000000,
        "last_ns": 120000000,
        "total_ns": 130000000,
    }
    proof["tag"] = fields["tag"]
    return timed, proof, fields


def test_clock():
    timed, proof, fields = make()
    sample = check.sample(timed, proof, fields)
    assert (
        sample["decode_tok_s"] == 100
        and sample["total_ms"] == 130
        and sample["ttft_ms"] == 100
    )
    assert sample["stop"] == "stop" and sample["output_sha256"] == timed["output"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("first_ns", True),
        ("total_ns", 119999999),
        ("first_ns", 120000000),
        ("tag", "x"),
        ("tokens", 5),
        ("output", "e" * 64),
        ("cache", "f" * 64),
    ],
)
def test_reject_different_measurement(key, value):
    timed, proof, fields = make()
    timed[key] = value
    with pytest.raises(ValueError):
        check.sample(timed, proof, fields)


def test_schedule():
    row, p, meta = make()
    row["events"] = [[1, 1, 1, 0]]
    run = {
        "method": "mtp",
        "timed": [row],
        "proof": check.ev.fingerprint([p]),
        "schedule": check.ev.fingerprint([row["events"]]),
    }
    args = ({"samples": [meta]}, [p])
    _, counts = check.rates(run, *args)
    assert counts["blocks"] == 1 and counts["matched"] == counts["neural_steps"] == 1
    with pytest.raises(ValueError):
        check.rates(run | {"schedule": "g"}, *args)
    with pytest.raises(ValueError):
        check.rates(run | {"proof": "h"}, *args)


def test_conditions():
    assert check.ORDER == "ABCCBA"
    assert check.mode("C") == "series" and check.mode("B") == "mtp"
    assert check.config("A") == {
        "ko_prefix": None,
        "thresholds": None,
        "wide_suffix": True,
        "rust_shortlist": False,
    }
    for key in "BC":
        policy = check.config(key)
        assert policy == {
            "ko_prefix": 65536,
            "thresholds": [0.33, 0.6],
            "wide_suffix": True,
            "rust_shortlist": True,
        }
    with pytest.raises(ValueError):
        check.config("Z")


def test_grouped_ratios():
    def panel(cost):
        return [
            {
                "tag": f"c1r{tag}n{i}",
                "output_tokens": 5,
                "total_ms": cost,
                "decode_tok_s": 4000 / cost,
            }
            for tag in (1, 2)
            for i in range(12)
        ]

    rows = panel(50) + panel(50)
    control = panel(100) + panel(100)
    summary = check.by_prompt(rows, control)
    for part in ("all", "decode"):
        assert summary[part]["primary_faster_prompts"] == 12
        assert summary[part]["primary_over_row"] == pytest.approx(2)
    damaged = deepcopy(rows)
    damaged[12]["tag"] = rows[0]["tag"]
    with pytest.raises(ValueError):
        check.by_prompt(damaged, control)
