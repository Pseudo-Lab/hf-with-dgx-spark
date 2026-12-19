"""Reject changed factors, incorrect layer indices and impossible counts."""

import unittest
from copy import deepcopy

import expert_factors_check as c


class Factors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control, cls.sample = c.controls(c.OUT.parent, False)
        cls.data = c.ev.read(c.OUT / "factors.json")

    def setUp(self):
        self.row = deepcopy(self.data["rows"][0])

    def check(self):
        c.layer(self.row, 0, self.control["rows"][0], self.sample["rows"][0])

    def reject(self):
        with self.assertRaises(ValueError):
            self.check()

    def test_full(self):
        out = c.report(self.data, c.OUT.parent, False)
        self.assertEqual(out["experts"], 10240)
        self.assertEqual(out["bytes_per_variant"], 170 * 2**20)

    def test_wrong_layer(self):
        self.row["layer"] = 1
        self.reject()

    def test_shared(self):
        self.row["values"]["joint_power"]["input"] = self.row["values"]["column"][
            "input"
        ]
        self.reject()

    def test_sample(self):
        self.row["values"]["joint"]["sample"] = self.row["values"]["joint_power"][
            "sample"
        ]
        self.reject()

    def test_count(self):
        for n in (1, True, 512 * 256 + 1):
            self.row["values"]["column"]["changed"] = n
            self.reject()

    def test_bad_digest(self):
        d = deepcopy(self.data)
        d["rows"][4]["file"] = "f" * 64
        with self.assertRaises(ValueError):
            c.verify(d)


if __name__ == "__main__":
    unittest.main()
