"""Check that a quicker replay only changes verification time."""

import copy
import unittest

import mixed_decode_gap as m
import test_mixed_decode_check as cases
from test_expert_gap import panel


class Gap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases.TestDecoding.setUpClass()
        cls.rows = m.check.validate_rows(
            cases.TestDecoding.rows, cases.TestDecoding.stock, cases.TestDecoding.ref
        )

    @staticmethod
    def arms():
        data = panel()
        ab = {k: copy.deepcopy(data["round_trip"]) for k in m.check.ARMS}
        return ab, data["hibana"]

    def test_time_budget(self):
        ab, peer = self.arms()
        for row in ab["base"]:
            row["decode_tok_s"] /= 2
            row["total_ms"] *= 2
        d = m.compare(ab, peer)
        self.assertAlmostEqual(d["remaining_ms_per_round"], 0)
        self.assertAlmostEqual(d["saved_ms_per_round"], d["break_even_ms_per_round"])

    def test_repeated_outputs(self):
        ab, peer = self.arms()
        for i in (5, 29):
            ab["unrolled"][i]["output_sha256"] = "d" * 64
        with self.assertRaises(ValueError):
            m.compare(ab, peer)

    def test_reordering(self):
        arms = m.samples(
            list(reversed(self.rows)), cases.TestDecoding.ref, cases.TestDecoding.stock
        )
        self.assertEqual(arms["base"], arms["unrolled"])
        self.assertEqual(len(arms["base"]), 48)
        for field in ("pair", "index", "schedule"):
            rows = copy.deepcopy(self.rows)
            rows[-1][field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                m.samples(rows, cases.TestDecoding.ref, cases.TestDecoding.stock)


if __name__ == "__main__":
    unittest.main()
