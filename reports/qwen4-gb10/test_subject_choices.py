"""Prove the review table fails closed on changed pairing or malformed entries."""

import copy
import unittest

import subject_choices as sc


class SubjectChoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = sc.read(sc.DATA / "selection.json")
        cls.data = {k: sc.read(sc.DATA / (k + ".json")) for k in sc.NAMES}

    def test_draw(self):
        plan = self.plan.copy()
        plan["items"] = self.plan["items"][::-1]
        with self.assertRaisesRegex(ValueError, "revision"):
            sc.rows(self.data, plan)

    def test_replacement(self):
        for field, pattern in (("output", "output"), ("total", "nanoseconds")):
            wrong = copy.deepcopy(self.data["parity"])
            wrong["timed"][-1][field] = 0
            wrong["verified"] = sc.stamp(
                {k: v for k, v in wrong.items() if k != "verified"}
            )
            with self.assertRaisesRegex(ValueError, pattern):
                sc.rows(self.data | {"parity": wrong}, self.plan)

    def test_bitwise(self):
        damaged = copy.deepcopy(self.data["lossless"])
        damaged["proof"][500]["cache"] = {}
        with self.assertRaisesRegex(ValueError, "BF16"):
            sc.rows(self.data | {"lossless": damaged}, self.plan)

    def test_split(self):
        records = sc.rows(self.data, self.plan)
        for j in (1, 2, 3):
            for grade in (0, 1, 2):
                full = sc.totals(records, j, grade)
                pieces = [
                    sc.totals([v for v in records if v[2] == m], j, grade)
                    for m in (0, 1, 2)
                ]
                for key in ("correct", "gained", "lost", "unchanged", "limit", "other"):
                    self.assertEqual(full[key], sum(p[key] for p in pieces))
                if j == 1:
                    self.assertEqual(full["unchanged"], 1000)
                    self.assertEqual((full["gained"], full["lost"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
