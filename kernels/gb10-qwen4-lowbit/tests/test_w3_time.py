"""The signed output path only handles at least three input rows."""

from collections import Counter

import pytest

import w3_time_check as check


def test_decode_coverage_checks_grouped_input_and_single_output_fallback():
    plan = [[1, 2, 4, 7], [1, 3, 5, 7], [1, 2, 4, 7]]
    # 1 + 2 + 3 + 5 + 8 = 19 positions are covered. Fill 108, then one.
    for seq in plan:
        seq.extend([5] * 18)
    sizes = check.base.trajectory(plan, True)
    counts = Counter()
    for d, n in sizes.items():
        counts[f"sq_2048_{d}"] = 30 * n
        counts[f"gate_kv_d{d}"] = 50 * n
        if d >= 4:
            counts[f"sq_4096_{d}"] = 40 * n
    calls = sizes.total()
    six = plan[0].count(5)
    counts.update(
        _product=40 * (sizes[1] + sizes[2]) + 10 * (calls - six - sizes[8]),
        _project=calls - six - sizes[8],
        project8_k2048_d6=10 * six,
        project8_k2048_d8=10 * sizes[8],
        project4_k2048_d6=six,
        project4_k2048_d8x2=sizes[8],
        w3_up=40 * calls,
        w3_down=40 * calls,
        delta_ab=30 * calls,
        _single=30 * calls,
        _hcproj=162 * calls,
    )
    check.coverage(counts, sizes, plan[0])
    counts["sq_4096_2"] = 40
    with pytest.raises(ValueError, match="4096"):
        check.coverage(counts, sizes, plan[0])
    del counts["sq_4096_2"]
    counts["_product"] -= 1
    with pytest.raises(ValueError, match="projection counts"):
        check.coverage(counts, sizes, plan[0])
    counts["_product"] += 1
    counts["w3_up"] -= 1
    with pytest.raises(ValueError, match="Incomplete"):
        check.coverage(counts, sizes, plan[0])
