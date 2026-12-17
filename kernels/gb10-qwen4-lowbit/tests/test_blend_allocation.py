"""Exercise count-based verification without GPU, checkpoints or network."""

from itertools import product
from random import Random

import pytest

import blend_allocation as a


@pytest.mark.parametrize("n", [1, 2, 4, 6])
@pytest.mark.parametrize("ties", [False, True])
def test_counts(n, ties):
    rng = Random(9 * n)
    scores = [
        [rng.randrange(1 if ties else 10**12) for _ in range(4)] for _ in range(n)
    ]
    baseline = sum(a.ELEMENTS) * n // 2 + 12500
    group = {}
    for m in product(range(4), repeat=n):
        raw = 12500 + (512 if any(m) else 0)
        for j in m:
            for k, w in enumerate(a.WIDTHS[j]):
                size = a.ELEMENTS[k]
                raw += (
                    size // 2
                    if w == 4
                    else size * 3 // 8 + size // 64 + 2 * a.COLUMNS[k] + 4096
                )
        total = sum(row[key] for row, key in zip(scores, m, strict=True))
        group.setdefault(raw, []).append((total, raw, m))
    for bound in (min(group), baseline + 512, sorted(group)[len(group) // 2]):
        rows = [v for x, w in group.items() if x <= bound for v in w]
        selected, count, possible = a.independent(scores, baseline, bound)
        assert count == sum(x <= bound for x in group)
        assert selected == min(rows)
        assert possible == len(rows)
    with pytest.raises(ValueError, match="feasible"):
        a.independent(scores, baseline, min(group) - 1)
