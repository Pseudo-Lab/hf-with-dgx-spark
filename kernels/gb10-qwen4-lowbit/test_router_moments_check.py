"""Checks for per-expert anchors, independent validation inputs and top-k scores."""

import copy
import unittest

import router_moments_check as audit


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = audit.read_anchor(audit.parent.parent.OUT, False)
        cls.sample = audit.ev.read(audit.OUT / "sample.json")

    def setUp(self):
        self.row = copy.deepcopy(self.sample["rows"][0])

    def reject(self):
        with self.assertRaises(ValueError):
            audit.audit(self.row, self.parent["rows"][0])

    def test_probability(self):
        self.row["model"][0] *= 1.2
        self.reject()

    def test_analytic_axis(self):
        self.row["model"][2] *= 1.01
        self.reject()

    def test_repeated_input(self):
        a, b = self.row["observations"]
        b["input"] = a["input"]
        self.reject()

    def test_seed(self):
        self.row["observations"][0]["seed"] += 1
        self.reject()

    def test_impossible_weight(self):
        x = self.row["observations"][1]["errors"]["routed"]
        x[2] = x[1] + 1
        self.reject()

    def test_control(self):
        self.row["cases"]["joint"]["column"] = "1" * 64
        self.reject()

    def test_validation_draw_count(self):
        d = copy.deepcopy(self.sample)
        d["protocol"]["draws"] *= 2
        d.pop("verified")
        d["verified"] = audit.ev.fingerprint(d)
        with self.assertRaisesRegex(ValueError, "Changed source or execution"):
            audit.report(d, self.parent, False)


if __name__ == "__main__":
    unittest.main()
