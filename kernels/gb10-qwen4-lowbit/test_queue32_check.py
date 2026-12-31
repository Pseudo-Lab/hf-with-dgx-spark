"""Lock each ablation and reject changes to its actual graph."""

import unittest
from itertools import product

import queue32_check as q


class TestQueue32(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(q.PROFILES, ("base", "planar", "paired", "both"))
        for x, y, z in product((False, True), repeat=3):
            ablations = [
                {"pairs": [1.17, 1.01 if t else 0.999], "selected": "p2w4"}
                for t in (x, y, z)
            ]
            expected = {
                "panels": q.PROFILES[int(x) + 2 * int(y)],
                "state": "p2w4" if z else None,
            }
            self.assertEqual(q.select(*ablations), expected)
            for s in ablations:
                s["pairs"].reverse()
            self.assertEqual(q.select(*ablations), expected)
            ablations[2]["pairs"] = [1, 2]
            self.assertIsNone(q.select(*ablations)["state"])
            ablations[0]["pairs"].pop()
            with self.assertRaises(ValueError):
                q.select(*ablations)

    def test_graph(self):
        for name in q.PROFILES:
            v = {"panels": name, "state": "p3w8"}
            experts, paired = q.kernels(v)
            self.assertEqual(paired, name in ("both", "paired"))
            self.assertEqual(
                experts["up"], "p8" if name in ("both", "planar") else "c4"
            )
            proof = {
                "expert_grid": q.tile.launches(experts),
                "attention_grid": q.state.panels.launches(paired),
                "calls": q.state.panels.names(q.tile.layout(experts), paired),
                "state": "p3w8",
                "delta_grid": {"batch_delta8": 120},
                "extra_bytes": 95846404,
                "setup_ns": 2000,
            }
            q.arm(proof, v)
            for key, bad in [
                ("expert_grid", []),
                ("attention_grid", []),
                ("calls", []),
                ("state", "p1w8"),
                ("delta_grid", {"batch_delta4": 120}),
                ("extra_bytes", 0),
                ("setup_ns", False),
            ]:
                with self.assertRaises(ValueError):
                    q.arm(proof | {key: bad}, v)


if __name__ == "__main__":
    unittest.main()
