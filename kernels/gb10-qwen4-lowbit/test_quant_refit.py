"""Negative controls for the no-calibration table refits."""

import json
import unittest

import quant_refit as q


class Refit(unittest.TestCase):
    def setUp(self):
        self.x = json.loads(q.OUT.read_bytes())
        h = next(iter(q.RUST))
        self.normal = self.x["builds"][h]["runs"]["normal"]
        self.alt = self.x["builds"][h]["runs"]["no-auto"]

    def reject(self, pattern):
        self.x["verified"] = q.ev.fingerprint(
            {k: v for k, v in self.x.items() if k != "verified"}
        )
        with self.assertRaisesRegex(ValueError, pattern):
            q.audit(self.x)

    def test_repeated(self):
        self.alt["binary"] = self.normal["binary"]
        self.reject("Identical executable")

    def test_mode(self):
        self.alt["flags"] = self.normal["flags"]
        self.reject("Different flags")

    def test_screen(self):
        self.normal["trials"]["row-2-1"][2][2] += 1e-14
        self.reject("training history")

    def test_learned(self):
        self.alt["refits"]["3"]["loss"][-1][1] += 1e-14
        self.reject("Different refit")

    def test_level_bit(self):
        book = self.normal["refits"]["3"]["book"]
        book[0][0] ^= 1
        book[1][0] ^= 1
        self.reject("Different signed grid|Invalid values")

    def test_words(self):
        self.alt["refits"]["2"]["words"] = self.alt["refits"]["3"]["words"]
        self.reject("Different refit")

    def test_wrong_weight_rows(self):
        self.x["inputs"].reverse()
        self.reject("Incorrect weights")

    def test_missing_compiler(self):
        self.x["builds"].popitem()
        self.reject("Missing compiler")


if __name__ == "__main__":
    unittest.main()
