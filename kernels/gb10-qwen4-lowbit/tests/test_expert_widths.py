"""Brute-force integer certificates, signed exchanges, ties and storage limits."""

import itertools
import random

import pytest

import blend_plan
import evidence as ev
import expert_widths as w


def choices(values):
    table = {}
    for path in itertools.product(range(4), repeat=len(values)):
        used = sum(w.COST[i] for i in path)
        cost = sum(x[j] for x, j in zip(values, path, strict=True))
        table[used] = min(cost, table.get(used, cost))
    return table


def verify(values, cap, best, warm):
    mask, d = w.solve(values, cap, warm=warm)
    assert d["used_kib"] == sum(w.COST[j] for j in mask) <= cap
    assert (
        best == d["objective"] == sum(x[j] for x, j in zip(values, mask, strict=True))
    )
    a, b = d["price"]
    lower = (
        sum(min(b * y + a * c for y, c in zip(x, w.COST, strict=True)) for x in values)
        - a * cap
    )
    assert lower == d["lower_numerator"] <= best * b
    assert best * b - lower == d["gap_numerator"]


def test_all_capacities_and_price_ties():
    for rows in [
        [[0, 0, 0, 0]],
        [[331, 220, 111, 0]] * 3,
        [[14, 22, 20, 4], [15, 3, 4, 3], [20, 16, 15, 11], [40, 10, 32, 3]],
        [[10**17, 5, 3, 1], [10**18, 5, 3, 2]],
    ]:
        table = choices(rows)
        best = table[0]
        for cap in range(max(table) + 3):
            best = min(best, table.get(cap, best))
            verify(rows, cap, best, cap % 3)


def test_optimal_with_and_without_exchange_pruning():
    rng = random.Random(34641)
    for n in range(1, 8):
        for case in range(18):
            rows = [
                [rng.randrange(5 if case % 2 else 10**13) for _ in range(4)]
                for _ in range(n)
            ]
            table = choices(rows)
            cap = rng.randint(0, 331 * n)
            optimum = min(y for x, y in table.items() if x <= cap)
            for warm in (0, 1, 200):
                verify(rows, cap, optimum, warm)


@pytest.mark.parametrize(
    "values,capacity",
    [
        ([], 3),
        ([[0] * 4], True),
        ([[0] * 4], -1),
        ([[1] * 3], 0),
        ([[0, 0, True, 0]], 1),
        ([[0, 1, 2, -1]], 1),
    ],
)
def test_bad_inputs(values, capacity):
    with pytest.raises(ValueError):
        w.solve(values, capacity)
    with pytest.raises(ValueError):
        w.choices([0] * 10239 + [False])


def test_bytes_match_native_layouts_and_per_expert_marginal_costs():
    scores = [[0] * 4] * 10240
    for j in range(4):
        mask = [j] * 10240
        p = w.details(mask, scores)
        native = blend_plan.footprint([j] * 40)
        for name in (
            "matrix_bytes",
            "model_bytes",
            "resident_bytes",
            "model_bpw",
            "expert_bpw",
        ):
            assert p[name] == native[name]
        # Keep both projections mixed in all layers. The constant
        # overhead is now exactly the reserve, without rebates.
        mask[0::256] = [0] * 40
        mask[1::256] = [3] * 40
        p = w.details(mask, scores)
        assert p["resident_bytes"] == w.RESERVE + 1024 * sum(w.COST[q] for q in mask)
        assert p["mixed"] == 80


def test_assignment_commitments():
    weight = ev.read(ev.OUT.parent / "channel4/weights.json")
    result = w.plans(weight)
    for name, tag in {
        "expert4": "258c2ce9ca081871559051f8d0a1e4ab1b9a6633082a5125d3feb95560fbc2e1",
        "expert35": "4ea218c4936e6215cf4158248d580c6f85d65b6e3f885467ae185abfc5b669ab",
    }.items():
        p = result["plans"][name]
        assert p["stats"]["mask_sha256"] == tag
        assert p["stats"]["objective"] < p["layer"]["objective"]
        assert p["stats"]["worst"] < p["layer"]["worst"]
        assert p["stats"]["resident_bytes"] <= p["reserved"] <= w.LIMITS[name]
    assert result["plans"]["expert35"]["stats"]["expert_bpw"] <= 3.5
    weight["rows"][1]["scores"][2][3] += 1
    with pytest.raises(ValueError):
        w.plans(weight)
