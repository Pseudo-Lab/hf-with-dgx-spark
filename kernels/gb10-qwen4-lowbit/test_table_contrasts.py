"""Small exact checks for clustered score differences and shared draws."""

import unittest
from copy import deepcopy

import table_contrasts as t


def fixture():
    out = {}
    for name in t.NAMES:
        rows = []
        for task in ("kmmlu", "ko", "en"):
            rows.append(
                {
                    "task": task,
                    "subject": task if task == "kmmlu" else "",
                    "row": 0,
                    "ids_sha256": task,
                    "correct": name == "scalar35",
                }
            )
        out[name] = rows
    return out


class Effects(unittest.TestCase):
    def test_sign_and_interaction(self):
        self.assertEqual(list(t.convert((10, 12, 13, 19)).values()), [2, 6, 3, 7, 4])
        with self.assertRaises(ValueError):
            t.convert((0, 0, 0))
        rows = t.grouped(fixture(), {"": 1, "kmmlu": 1})
        self.assertEqual(rows, [(0, 2, 0, 0), (0, 1, 0, 0)])
        metrics = t.bounds(rows, [1, 1], 3, 64)
        self.assertEqual(metrics["scalar_width"]["simultaneous_pp"], [100.0, 100.0])
        self.assertEqual(metrics["interaction"]["interval_pp"], [-100.0, -100.0])

    def test_unmatched(self):
        rows = fixture()
        for wrong in ({"correct": 1}, {"row": 1}, {"ids_sha256": "X"}, {"task": "ko"}):
            copy = deepcopy(rows)
            copy["pair25"][-1].update(wrong)
            self.assertRaises(ValueError, t.grouped, copy, {"": 1, "kmmlu": 1})
        self.assertRaises(ValueError, t.grouped, rows, {"": 2, "kmmlu": 1})
        rows.pop("scalar25")
        self.assertRaises(ValueError, t.grouped, rows, {"": 1, "kmmlu": 1})

    def test_joint_bounds(self):
        # Identical effects cancel for each matched resample.
        rows = [(0, 2, 0, 2), (1, 0, 1, 0), (2, 0, 2, 0)]
        result = t.bounds(rows, [3], 6, 80)
        self.assertEqual(result["interaction"]["interval_pp"], [0.0, 0.0])
        self.assertEqual(result["pair_at_35"]["interval_pp"], [0.0, 0.0])
        widths = set()
        for stats in result.values():
            a, b = stats["simultaneous_pp"]
            self.assertLessEqual(a, stats["delta_pp"])
            self.assertGreaterEqual(b, stats["delta_pp"])
            widths.add(round(b - a, 6))
        self.assertEqual(len(widths), 1)


if __name__ == "__main__":
    unittest.main()
