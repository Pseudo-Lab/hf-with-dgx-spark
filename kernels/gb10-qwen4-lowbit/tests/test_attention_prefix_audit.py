"""Reject missing QSA positions, DeltaNet fallbacks and biased timing."""

from copy import deepcopy

import pytest

import attention_prefix_check as check


@pytest.mark.parametrize("profile", check.BUDGET)
@pytest.mark.parametrize("n", [8192, 30720])
def test_storage(n, profile):
    m, p, q, d, count = check.layout(n, profile)
    assert m == n and p == n - 320
    assert d * count <= check.BUDGET[profile]
    assert count == (8 if profile == "lossless-plus" and n == 30720 else 30)
    if n == 30720:
        assert q == 595722240 and d == 758935552


def sample(n, profile, name, arm="D"):
    m, p, q, d, count = check.layout(n, profile)
    tokens = n - 7 if name == "shorter" else n
    anchor = name == "anchor"
    qsa = (
        [
            {
                "layer": i,
                "tokens": tokens,
                "rows": 0 if anchor else m - 128,
                "storage": q,
            }
            for i in check.QSA
        ]
        if arm in "CD"
        else []
    )
    delta = []
    if arm == "D":
        for j, i in enumerate(check.DELTA):
            action = ("save" if anchor else "hit") if j < count else "budget"
            delta.append(
                {
                    "layer": i,
                    "tokens": tokens,
                    "action": action,
                    "rows": p if action == "hit" else 0,
                    "storage": d if j < count else 0,
                }
            )
    return {
        "qsa": qsa,
        "delta": delta,
        "scans": 30 + (count if anchor and arm == "D" else 0),
    }


@pytest.mark.parametrize("arm", "ABCD")
@pytest.mark.parametrize("name", check.CASES)
def test_counts(arm, name):
    row = sample(30720, "lossless-plus", name, arm)
    check.counters(row, arm, 30720, "lossless-plus", name)
    row["scans"] += 1
    with pytest.raises(ValueError):
        check.counters(row, arm, 30720, "lossless-plus", name)


@pytest.mark.parametrize(
    "which,k,v",
    [
        ("qsa", "layer", 0),
        ("qsa", "rows", 129),
        ("qsa", "rows", 8193),
        ("qsa", "tokens", 8192),
        ("qsa", "storage", 0),
        ("delta", "layer", 3),
        ("delta", "action", "backend"),
        ("delta", "rows", 4096),
        ("delta", "storage", 0),
        ("delta", "tokens", 8192),
    ],
)
def test_counter_tampering(which, k, v):
    row = sample(8192, "channel4", "shorter")
    row[which][0][k] = v
    with pytest.raises(ValueError):
        check.counters(row, "D", 8192, "channel4", "shorter")


def test_paired():
    row = sample(8192, "channel4", "tail1")
    row.update(total_ns=55000000, first_ns=45000000, peak=52123, reuse={"hits": 70})
    second = deepcopy(row)
    second["total_ns"] += 2000000
    assert check.measure([row, second])["wall_ms"] == 56
    second["qsa"][0]["rows"] = 0
    with pytest.raises(ValueError):
        check.measure([row, second])


def test_order():
    assert check.ORDER == "ABCDDCBA"
    for i in range(4):
        left, right = check.cases(i), check.cases(7 - i)
        assert left[0] == right[0] == "anchor"
        assert left[1:] == tuple(reversed(right[1:]))
