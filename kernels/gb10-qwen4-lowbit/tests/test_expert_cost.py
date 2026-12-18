"""Reject missing kernel launches and corrupted step counts without a CUDA device."""

from collections import Counter

import pytest

import expert_cost_check as audit


@pytest.mark.parametrize(
    ("profile", "w3", "p4", "down"),
    [("channel4", 11, 29, 40), ("expert4", 0, 0, 3), ("expert35", 9, 0, 0)],
)
def test_coverage(profile, w3, p4, down):
    scale = 43
    n = Counter(
        w3_up=w3,
        p4_up=p4,
        mixed_up=40 - w3 - p4,
        p4_down=down,
        mixed_down=40 - down,
        delta_ab=30,
    )
    counts = Counter({k: v * scale for k, v in n.items()})
    audit.coverage(counts, scale, profile)
    for key in n:
        damaged = counts.copy()
        damaged[key] += 1
        with pytest.raises(ValueError):
            audit.coverage(damaged, scale, profile)
    # Swap equal numbers of calls, preserving both the grand total and
    # number of mixed projections.
    counts["p4_up"] += 1
    counts["p4_down"] -= 1
    counts["mixed_up"] -= 1
    counts["mixed_down"] += 1
    with pytest.raises(ValueError):
        audit.coverage(counts, scale, profile)


def test_step_and_time():
    plan = [[2, 7] + [7] * 15, [3, 7] + [7] * 15, [2, 7] + [7] * 15]
    with pytest.raises(ValueError):
        audit.base.trajectory(plan, True)
    bad = {
        "calls": 1000,
        "kernel_ns": 147,
        "ids": audit.base.token([3]),
        "plan": audit.base.token(plan),
        "by_name": {"mixed_up": [999, 147]},
    }
    with pytest.raises(ValueError):
        audit.base.counters(bad, plan, [3], audit.classify)
