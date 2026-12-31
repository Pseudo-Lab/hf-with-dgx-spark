"""Reject different comparison populations before computing a quality interval."""

import copy
import unittest

import competition as c


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ours, cls.times = c.target()
        cls.peer = c.load("sparkles/df.json")["answers"]["results"]
        cls.draws = [list(range(350))]

    def test_full_census_and_identity(self):
        a = c.paired_comparison(self.ours, self.times, self.peer, self.draws)
        self.assertEqual((a["peer_only"], a["ours_only"], a["same_ids"]), (25, 21, 150))
        self.assertEqual(a["peer_faster"], 338)
        self.assertAlmostEqual(a["delta_pp"], 400 / 450)
        self.assertAlmostEqual(
            a["correct_min_ratio"],
            (317 / 313) * (sum(self.times) / sum(x["total_ms"] for x in self.peer)),
        )
        for k in ("delta_pp", "correct_min_ratio"):
            self.assertAlmostEqual(
                a[k], a["delta_interval" if k == "delta_pp" else "ratio_interval"][0]
            )

    def test_shifted_rows_and_duplicates(self):
        for rows in (self.peer[:-1], self.peer[::-1], [self.peer[1], *self.peer[1:]]):
            with self.assertRaises(ValueError):
                c.paired_comparison(self.ours, self.times, rows, self.draws)

    def test_incompatible_answers(self):
        for k, bad in [
            ("ids_sha256", "0" * 64),
            ("correct", 1),
            ("total_ms", 0),
            ("row", 999999),
        ]:
            rows = copy.deepcopy(self.peer)
            rows[0][k] = bad
            with self.assertRaises(ValueError):
                c.paired_comparison(self.ours, self.times, rows, self.draws)

    def test_tokens_are_not_a_grade(self):
        original = self.ours[0]
        self.assertTrue(
            c.same(original, original | {"correct": not original["correct"]})
        )
        for k, bad in [
            ("output_sha256", "f" * 64),
            ("length", 999),
            ("eos", not original["eos"]),
        ]:
            self.assertFalse(c.same(original, original | {k: bad}))


if __name__ == "__main__":
    unittest.main()
