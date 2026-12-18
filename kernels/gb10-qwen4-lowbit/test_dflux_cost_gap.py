"""Guard index alignment, two timing repeats and signs in the decoder comparison."""

import copy
import unittest

import dflux_cost_gap as g
from test_expert_gap import panel


class TestOffsets(unittest.TestCase):
    def test_offsets(self):
        # Prefill has supplied one ID. A final single token has no proposal.
        a = g.starts("112010", "030000", 6)
        b = g.starts("33", "03", 6)
        self.assertEqual(a, {1: (1, 1, 3), 3: (2, 0, 0), 4: (1, 0, 0)})
        self.assertEqual(b, {1: (3, 3, 3)})
        v = g.align(a, b)
        self.assertEqual(v["common"], 1)
        self.assertEqual(v["longer_width"], 1)
        self.assertEqual(v["hits_at_equal_delta"], 2)
        self.assertEqual(g.align(b, a)["hits_at_equal_delta"], -2)

    def test_side_change(self):
        a = {1: (1, 0, 0), 2: (1, 1, 4), 4: (1, 0, 0)}
        b = {1: (3, 1, 1), 3: (1, 0, 0), 4: (1, 0, 0)}
        v = g.align(a, b)
        self.assertEqual(v["common"], 2)
        self.assertEqual(v["more_available"], 1)
        self.assertEqual(v["hits_at_equal_delta"], 0)
        self.assertEqual(v["more_at_equal"], 0)
        with self.assertRaises(ValueError):
            g.align(a, {4: (1, 0, 0)})

    def test_illegal(self):
        for c, f in [
            ("21", "02"),
            ("11", "00"),
            ("11", "07"),
            ("10", "00"),
            ("10", "0000"),
            ("11", "FF"),
        ]:
            with self.subTest(c=c, f=f), self.assertRaises(ValueError):
                g.starts(c, f, 6)

    def test_constant(self):
        ref = panel()
        rows = {k: copy.deepcopy(ref["round_trip"]) for k in "ABC"}
        rounds = [
            {j + 1: (1, 0, 0) for j in range(t["rounds"])} for t in rows["A"][:24]
        ]
        blocks = {k: rounds[:] for k in rows}
        r = g.analyze(rows, blocks, ref["hibana"])
        for key in ("BA", "CB", "CA"):
            self.assertEqual(r["comparison"][key]["cost"]["total_ms"], 0)
            self.assertEqual(r["comparison"][key]["swaps"]["extreme"], 4096)
        blocks["A"].pop()
        with self.assertRaises(ValueError):
            g.analyze(rows, blocks, ref["hibana"])
        blocks["A"].append({1: (1, 0, 0)})
        with self.assertRaises(ValueError):
            g.analyze(rows, blocks, ref["hibana"])


if __name__ == "__main__":
    unittest.main()
