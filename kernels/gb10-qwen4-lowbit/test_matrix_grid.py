"""Failure probes for CPU table selection and full-input attestations."""

import unittest
from copy import deepcopy

import matrix_grid_check as c


def fake():
    rows = {}
    for k in c.MODES:
        steps = [0] if k == "fixed" else c.STEPS
        rows[k] = {
            "trace": [[step, 0.2, 0.3, 0.4, 0.5] for step in steps],
            "book": "a" * 64,
            "step": 0,
        }
    return rows


class Grids(unittest.TestCase):
    def test_disjoint(self):
        d = fake()
        d["weighted"]["trace"][-1][3] = 0.1
        d["local"]["trace"][1][4] = 0.001
        with self.assertRaisesRegex(ValueError, "stopping"):
            c.select(d)
        d["weighted"]["step"] = 32
        self.assertEqual(c.select(d), "weighted")
        d["fixed"]["trace"][0][3] = float("nan")
        with self.assertRaisesRegex(ValueError, "score"):
            c.select(d)

    def test_step(self):
        d = fake()
        d["local"]["trace"].pop()
        with self.assertRaisesRegex(ValueError, "length"):
            c.select(d)
        del d["local"]
        with self.assertRaisesRegex(ValueError, "mode"):
            c.select(d)

    def test_mirror(self):
        p = [0xBE80, 0xBE00, 0x3E00, 0x3E80]
        block = [p, [n ^ 32768 for n in p]] * 42
        self.assertEqual(c.pad(block)[84:], (block[:16] * 3)[:44])
        damaged = deepcopy(block)
        damaged[1][0] ^= 1
        with self.assertRaisesRegex(ValueError, "mirror"):
            c.pad(damaged)
        with self.assertRaisesRegex(ValueError, "radix"):
            c.pad(block[:-1])

    def test_weights(self):
        b = c.compare([0.03, 0.06] * 40, [0.03, 0.03] * 40)
        self.assertEqual(b["wins"], 40)
        self.assertAlmostEqual(b["both"]["before"], 0.04)
        self.assertAlmostEqual(b["both"]["reduction"], 0.25)
        with self.assertRaisesRegex(ValueError, "loss"):
            c.compare([0.03], [0.01])

    def test_tally(self):
        a = {
            "rows": [[10.0, 1.0, 9.0, 10240, 0, 0] for _ in range(80)],
            "tags": [819200] + [0] * 83,
            "words": "0" * 64,
        }
        self.assertEqual(c.trial(a, a)["wins"], 0)
        a["tags"][:2] = [819199, 1]
        with self.assertRaisesRegex(ValueError, "counts"):
            c.trial(a, a)

    def test_missing_control(self):
        row = {
            "layer": 0,
            "side": "gate",
            "energy": 10.0,
            "input": "e" * 64,
            "candidates": {"84": {"words": "a" * 64, "loss": 1.0}, "64": {}},
        }
        b = deepcopy(row)
        b["candidates"]["64"]["loss"] = 0.1
        with self.assertRaisesRegex(ValueError, "banks"):
            c.full([row], {"rows": [b]}, {}, [[]], [])


if __name__ == "__main__":
    unittest.main()
