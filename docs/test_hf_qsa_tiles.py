"""Grid boundaries, balanced timing order and negative controls for packed QSA."""

import unittest
from copy import deepcopy
from itertools import pairwise, permutations

import check_hf_qsa_tiles as q


def example(n):
    return [
        {
            "index": i,
            "order": q.order(i),
            "ms": {name: [float(4 - j)] * 4 for j, name in enumerate(q.NAMES)},
            "selected": "attend_pairs" if n >= 30720 else "attend_bands",
            "rows": ((n + 127) // 128) * 128,
            "mask": "f" * 64,
            "sequence": "0" * 64,
        }
        for i in range(10)
    ]


class Captured(unittest.TestCase):
    def test_order(self):
        for i in range(10):
            for axis in (q.order(i), zip(*q.order(i), strict=True)):
                for row in axis:
                    self.assertCountEqual(row, q.NAMES)
            self.assertCountEqual(
                [p for row in q.order(i) for p in pairwise(row)],
                permutations(q.NAMES, 2),
            )

    def test_boundary(self):
        self.assertEqual(q.PAIR_START, 30720)
        for n in (24576, 30719, 30720, 30721, 32257):
            result = q.summarize(example(n), n)
            self.assertEqual(result["speedup"], 4 if n >= 30720 else 2)
            self.assertEqual(result["wins"], 10)
            self.assertEqual(result["ms"]["attend_grouped"], 40.0)

    def test_corrupt(self):
        base = example(30719)
        self.assertRaises(ValueError, q.summarize, base[:-1], 30719)
        self.assertRaises(ValueError, q.summarize, base, 30720)
        for key, bad in [
            ("rows", 30719),
            ("selected", "attend_pairs"),
            ("index", False),
            ("order", q.order(1)),
            ("mask", "bad"),
            ("sequence", "0" * 63),
            ("ms", {}),
            ("extra", True),
        ]:
            d = deepcopy(base)
            d[0][key] = bad
            self.assertRaises(ValueError, q.summarize, d, 30719)
        for bad in (True, float("nan"), float("inf"), 0.0, -1.0):
            d = deepcopy(base)
            d[7]["ms"][q.NAMES[2]][1] = bad
            self.assertRaises(ValueError, q.summarize, d, 30719)


if __name__ == "__main__":
    unittest.main()
