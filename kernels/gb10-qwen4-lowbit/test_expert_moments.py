"""Reject wrong projections or physically inconsistent scores without PyTorch."""

import unittest

import expert_moments_check as c


class TestMoments(unittest.TestCase):
    def setUp(self):
        self.row = c.ev.read(c.OUT / "sample.json")["rows"][0]
        self.old = c.control()[0]["rows"]

    def check(self):
        c.audit_row(self.row, 0, self.old)

    def reject(self):
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            self.check()

    def test_single_expert(self):
        d = c.ev.read(c.OUT / "sample.json")["rows"][4]
        c.audit_row(d, 4, self.old)
        d["cases"]["base"]["down"] = self.old[9]["old_vs_cache"]["base"][0]
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            c.audit_row(d, 4, self.old)

    def test_bound(self):
        self.check()
        self.row["cases"]["joint"]["terms"][2] *= 3
        self.reject()

    def test_provenance(self):
        self.row["input"].reverse()
        self.reject()

    def test_fixed(self):
        self.row["cases"]["column"]["scale_changes"] = 1
        self.reject()

    def test_count(self):
        self.row["cases"]["joint"]["column_changes"] = 513
        self.reject()


if __name__ == "__main__":
    unittest.main()
