"""Reject changes to a cohort or evidence of an extra instrumentation path."""

import unittest

import cohort_projection_check as chk


class Projection(unittest.TestCase):
    def setUp(self):
        self.proof = [{"tokens": 6, "output": s * 64} for s in "abcd"]
        self.takes = ["4444", "1111"]
        self.record = {
            "outputs": [q["output"] for q in self.proof],
            "first": 2000000,
            "wall": 10000000,
            "events": None,
            "commits": self.takes,
        }

    def test_no_events(self):
        def attempt(**changes):
            return chk.sample(
                self.record | changes, self.proof, self.takes, instrumented=False
            )

        self.assertEqual(
            attempt(), {"decode_tps": 2500.0, "first_ms": 2.0, "aggregate_tps": 2400.0}
        )
        for fake in (
            {"outputs": self.record["outputs"][::-1]},
            {"commits": ["3333", "2222"]},
            {"events": []},
            {"wall": 1},
            {"first": False},
        ):
            with self.assertRaises(ValueError):
                attempt(**fake)

    def test_probe(self):
        def attempt(**changes):
            row = (
                self.record
                | {"wall": None, "first": None, "events": [2000000, 3000000]}
                | changes
            )
            return chk.sample(row, self.proof, self.takes, instrumented=True)

        self.assertEqual(attempt(), 2.5)
        for fake in (
            {"first": 7},
            {"wall": 99},
            {"events": [1234]},
            {"events": [0, 345]},
            {"events": [1.0, 1000]},
        ):
            with self.assertRaises(ValueError):
                attempt(**fake)

    def test_order(self):
        self.assertEqual(
            chk.ORDER, ("separate", "qo", "routes", "routes", "qo", "separate")
        )
        self.assertEqual(
            [list(chk.switches(k).values()) for k in chk.MODES],
            [[False, False], [True, False], [True, True]],
        )
        with self.assertRaises(ValueError):
            chk.switches("both")


if __name__ == "__main__":
    unittest.main()
