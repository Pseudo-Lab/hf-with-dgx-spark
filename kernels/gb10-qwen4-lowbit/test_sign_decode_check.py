"""Control the timed shape, ordering and exact output checks for one position."""

import unittest
from copy import deepcopy

import sign_decode_check as c


class Signed(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(c.LAYERS), len(set(c.LAYERS)))
        self.assertFalse(set(c.LAYERS) & {0, 5, 7, 9, 17, 21, 23, 27, 33, 37, 39})
        self.assertEqual(len(c.ORDERS), 24)
        self.assertEqual(len(set(c.ORDERS)), 6)
        for q in c.ORDERS:
            self.assertEqual(set(q), set(c.POLICIES))
            self.assertEqual(c.ORDERS.count(q), 4)

    def test_geometry_and_replay(self):
        for side in ("gate_up", "down"):
            for bits in (2, 3):
                source = "1" * 64
                weights = {(1, side + "_proj"): source}
                m, k = c.grid.GEOMETRY[side]
                width = 8 * bits + 7
                name = "up" if side == "gate_up" else "down"
                ref = "b" * 64
                row = {
                    "layer": 1,
                    "side": side,
                    "bits": bits,
                    "input": source,
                    "groups": 32,
                    "activations": "a" * 64,
                    "routing": "f" * 64,
                    "canonical": "2" * 64,
                    "words": "c" * 64,
                    "reference": ref,
                    "reference_values": 256 * m,
                    "table_bytes": 2048,
                    "weights_bytes": m * k * 4 * width,
                    "results": {},
                }
                for i, (p, suffix) in enumerate(
                    [("canonical", ""), ("stream", "_stream"), ("token", "_token")], 1
                ):
                    row["results"][p] = {
                        "entry": f"sign128_{width}{suffix}_{name}",
                        "calls": 32,
                        "checks": [ref] * 3,
                        "ns": [32000 * i] * 24,
                    }
                key = 1, side, bits
                self.assertEqual(c.case(row, key, weights), [1, 2, 3])
                for field, value in (
                    ("groups", 16),
                    ("weights_bytes", 1),
                    ("input", "c" * 64),
                    ("reference_values", m),
                    ("table_bytes", 4096),
                ):
                    self.assertRaises(
                        ValueError, c.case, {**row, field: value}, key, weights
                    )
                for field, value in (
                    ("entry", f"sign128_{width}_{name}"),
                    ("calls", 1),
                    ("ns", [1] * 23),
                    ("ns", [True] * 24),
                    ("checks", [ref] * 2),
                    ("checks", [ref, ref, "a" * 64]),
                ):
                    changed = deepcopy(row)
                    changed["results"]["token"][field] = value
                    self.assertRaises(ValueError, c.case, changed, key, weights)


if __name__ == "__main__":
    unittest.main()
