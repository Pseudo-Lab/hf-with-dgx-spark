"""Check the order, proof binding, route table and first-token arithmetic."""

import itertools
from collections import Counter

import pytest

import prefill_latency_check as c


def test_permutations():
    for i in range(len(c.CASES)):
        seq = c.order(i)
        groups = [tuple(seq[k : k + 3]) for k in range(0, 18, 3)]
        assert sorted(groups) == sorted(itertools.permutations(c.METHODS))
        for slot in zip(*groups, strict=True):
            assert Counter(slot) == dict.fromkeys(c.METHODS, 2)


@pytest.fixture
def data():
    trace = {"output_sha256": "a" * 64, "state": {"name": "x"}}
    ref = {"prefix": "b" * 64, "trace": trace}
    row = {
        "name": "short",
        "jobs": [[0, 196, 0, 0, 0, 0, 392, 2] for _ in range(40)],
        "proof": [
            {
                "method": k,
                "trace": c.ev.fingerprint(trace),
                "screened": c.ev.fingerprint([trace["output_sha256"], trace["state"]]),
            }
            for k in c.METHODS
        ],
        "timed": [
            {
                "method": k,
                "output_tokens": 16,
                "output_sha256": ref["prefix"],
                "ttft_ms": {"single": 12, "earlier": 20, "tuned": 10}[k],
                "total_ms": 171,
                "decode_tok_s": 100,
            }
            for k in c.order(0)
        ],
    }
    return row, ref


def test_time_pairs(data):
    result = c.summarize_row(*data, 0)
    assert result[:13] == ["short", 49, 12, 20, 10, 1.2, 1.2, 1.2, 6, 2, 2, 2, 6]


@pytest.mark.parametrize(
    "key",
    [
        "trace",
        "screened",
        "order",
        "prefix",
        "jobs",
        "missing",
        "count",
        "elapsed",
        "clock",
        "entries",
    ],
)
def test_reject_mismatch(data, key):
    row, ref = data
    if key in ("trace", "screened"):
        row["proof"][2][key] = "c" * 64
    elif key == "order":
        row["timed"].reverse()
        row["timed"][0]["method"] = "earlier"
    elif key == "prefix":
        ref["prefix"] = "e" * 64
    elif key == "jobs":
        row["jobs"][2][4] = 1
    elif key == "missing":
        row["jobs"].pop()
    elif key == "count":
        row["timed"][1]["output_tokens"] = 15
    elif key == "elapsed":
        row["timed"][5]["total_ms"] = 100
    elif key == "clock":
        row["timed"][7]["ttft_ms"] = float("inf")
    else:
        row["jobs"][4][6] = 7
    with pytest.raises(ValueError):
        c.summarize_row(row, ref, 0)
