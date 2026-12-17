"""The signed output path only handles at least three input rows."""

from collections import Counter

import pytest

import w3_time_check as check


def test_decode_coverage_checks_grouped_input_and_single_output_fallback():
    plan = [[1, 2, 5, 7], [1, 3, 5, 7], [1, 2, 5, 7]]
    # 1 + 2 + 3 + 6 + 8 = 20 positions are covered. Fill 108 more.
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
    counts.update(
        w3_up=40 * calls,
        w3_down=40 * calls,
        delta_ab=30 * calls,
        _single=30 * calls,
        _hcproj=162 * calls,
    )
    check.coverage(counts, sizes)
    counts["sq_4096_2"] = 40
    with pytest.raises(ValueError, match="4096"):
        check.coverage(counts, sizes)
    del counts["sq_4096_2"]
    counts["w3_up"] -= 1
    with pytest.raises(ValueError, match="Incomplete"):
        check.coverage(counts, sizes)
