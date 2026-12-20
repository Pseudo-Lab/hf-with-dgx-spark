"""Offline negative controls, without NumPy or the original weights."""

import unittest

import quant_refit_order as q


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.d = q.ev.read(q.OUT)
        self.t = self.d["bits"]["2"]

    def reject(self, why):
        self.d.pop("verified")
        self.d["verified"] = q.ev.fingerprint(self.d)
        with self.assertRaisesRegex(ValueError, why):
            q.audit(self.d, q.fit.reference(False))

    def test_mask(self):
        self.t["modes"]["last"]["by_matrix"][0][0] = 0
        self.reject("Impossible mismatch counts")

    def test_original(self):
        self.t["modes"]["serial"]["sha"] = self.t["modes"]["last"]["sha"]
        self.reject("Wrong oracle")

    def test_bit(self):
        self.t["one_bit"]["0"] = self.t["modes"]["serial"]["sha"]
        self.reject("Incomplete bit")

    def test_counts(self):
        self.t["modes"]["pairwise"]["counts"][0] += 1
        self.reject("Inconsistent totals")

    def test_ties(self):
        self.t["modes"]["last"]["tied_tags"] += 1
        self.reject("Wrong tie")

    def test_sse(self):
        self.t["modes"]["serial"]["sse"] += 0.25
        self.reject("Different squared error")


if __name__ == "__main__":
    unittest.main()
