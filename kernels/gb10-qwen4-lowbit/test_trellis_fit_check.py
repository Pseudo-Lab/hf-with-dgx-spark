"""Test the measurement contract with no torch or CUDA dependency."""

import unittest
from copy import deepcopy

import trellis_fit_check as run


class TrellisFit(unittest.TestCase):
    def test_weights_only(self):
        _, options, budget = run.inputs(run.ev.OUT, False)
        self.assertEqual(budget["model_bytes"], 20_971_890_528)
        self.assertEqual(run.expected(options, "A"), {})
        self.assertEqual(
            run.expected(options, "B"),
            {
                "survivor_exp2": 1744,
                "panel_fit2": 1744,
                "survivor_exp3": 3408,
                "panel_fit3": 3408,
                "trellis2_pos": 641,
                "trellis2_neg": 1,
                "trellis2_first": 642,
                "survivor_ple2": 1284,
            },
        )
        with self.assertRaises(ValueError):
            run.expected(options, "C")
        with self.assertRaises(ValueError):
            run.expected(dict(options, bits=[[2, 2]] * 40), "B")

    def test_different_outputs(self):
        a = {
            "build": {"hash": "f" * 40},
            "tensors": {"sha256": "e" * 64},
            "traces": {"cache": [0, 1]},
            "quality": [0.0],
        }
        run.matched(a, dict(a, ns=1))
        for key in a:
            b = deepcopy(a)
            b[key] = [-0.0] if key == "quality" else {}
            with self.assertRaisesRegex(ValueError, "Changed " + key):
                run.matched(a, b)


if __name__ == "__main__":
    unittest.main()
