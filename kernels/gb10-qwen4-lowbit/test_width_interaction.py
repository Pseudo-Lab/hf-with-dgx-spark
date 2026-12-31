"""Small exhaustive checks independent of the 10,240-expert records."""

import unittest
from itertools import product

import width_interaction as study

CONTEXTS = ("w3", "p4", "average")


def marginal(row, context):
    a, b, c, d = row
    if context == "w3":
        return 2 * (a - c), 2 * (a - b)
    if context == "p4":
        return 2 * (b - d), 2 * (c - d)
    return (a - c) + (b - d), (a - b) + (c - d)


def loss(rows, assignment):
    return sum(row[j] for row, j in zip(rows, assignment, strict=True))


class Interactions(unittest.TestCase):
    def test_conditioning(self):
        for row in product((0, 1, 2, 10**15), repeat=4):
            for context in CONTEXTS:
                scores, limit = study.approximate(row, context)
                up, down = marginal(row, context)
                self.assertEqual(
                    [scores[0] - q for q in scores], [0, down, up, up + down]
                )
                err = [2 * v - p for v, p in zip(row, scores, strict=True)]
                self.assertEqual(limit, max(err) - min(err))
                self.assertEqual(min(scores), 0)
                self.assertEqual(scores[0] + scores[3], scores[1] + scores[2])

    def test_discrete_regret(self):
        # Zero interactions, both signs, non-monotone costs, ties, huge scores.
        rows = [
            (85, 74, 53, 42),
            (70, 55, 51, 3),
            (9, 7, 5, 10),
            (5, 5, 5, 5),
            (10**14, 5, 1, 0),
        ]
        feasible = list(product(range(4), repeat=len(rows)))
        costs = {m: sum((0, 111, 220, 331)[v] for v in m) for m in feasible}
        strict = set()
        for capacity in {0, 110, 112, 10**5, *costs.values()}:
            possible = [m for m in feasible if costs[m] <= capacity]
            reference = min(possible, key=lambda m: loss(rows, m))
            for context in CONTEXTS:
                scores = [study.approximate(r, context)[0] for r in rows]
                pick, record = study.allocation(rows, capacity, reference, context)
                self.assertIn(tuple(pick), possible)
                self.assertEqual(
                    loss(scores, pick), min(loss(scores, m) for m in possible)
                )
                gap = loss(rows, pick) - loss(rows, reference)
                self.assertEqual(gap, record["loss_increase"])
                self.assertGreaterEqual(record["twice_bound"], 2 * gap)
                if gap:
                    strict.add(context)
        self.assertEqual(strict, set(CONTEXTS))

    def test_independence(self):
        rows = [(26, 19, 11, 4), (51, 25, 26, 0)]
        ref, _ = study.widths.solve(rows, 331)
        for context in CONTEXTS:
            _, rec = study.allocation(rows, 331, ref, context)
            self.assertEqual((rec["loss_increase"], rec["twice_bound"]), (0, 0))

    def test_changed_projections(self):
        self.assertEqual(
            study.changes([0, 1, 2, 3], [0, 3, 3, 0]),
            {"experts": 3, "up": 2, "down": 2, "both": 1},
        )

    def test_tail_per_layer(self):
        values = [(0, i, 0, i + 10**6) for i in range(256)] * 40
        mask = [1] * 256 * 39 + [3] * 256
        self.assertEqual(
            study.risk(values, mask),
            {str(k): 40 * sum(range(256 - k, 256)) + k * 10**6 for k in (1, 8, 256)},
        )
        for bad in (mask[:-1], mask + [0], [False] * len(mask), [4] * len(mask)):
            with self.assertRaises(ValueError):
                study.risk(values, bad)

    def test_invalid(self):
        for row in (
            (0, 0, 0),
            (1, 2, 3, 4, 5),
            (False, 0, 0, 3),
            (0.0, 0, 3, 3),
            (1, -1, 3, 4),
        ):
            with self.assertRaises(ValueError):
                study.approximate(row, "w3")
        with self.assertRaises(ValueError):
            study.approximate((1, 2, 3, 4), "auto")
        with self.assertRaises(ValueError):
            study.allocation([(1, 2, 3, 4)], 99, [1], "w3")


if __name__ == "__main__":
    unittest.main()
