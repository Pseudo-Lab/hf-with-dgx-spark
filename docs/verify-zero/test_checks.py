"""Confirm that incorrect comparisons cannot stand in for a rejection."""

import json
import unittest
from copy import deepcopy

import check


class SignedZeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(check.OUT.read_text())
        check.verify(cls.report)

    def test_corrupt(self):
        for case, key, value in [
            ("corrected", "mismatch", 1),
            ("original", "mismatch", 0),
            ("corrected", "trailing_negative_zero", 0),
            ("original", "elements", 2176 * 16 * 256 + 1),
            ("corrected", "reference", "0" * 64),
            ("original", "measured", "0" * 64),
            ("original", "input", ["0" * 64] * 4),
        ]:
            with self.subTest(case=case, field=key), self.assertRaises(ValueError):
                data = deepcopy(self.report)
                data["decisions"]["stock"][case]["diagnostic"][key] = value
                check.verify(data)

    def test_missing_or_mislabeled(self):
        data = deepcopy(self.report)
        del data["decisions"]["suite"]["restored"]
        with self.assertRaises(ValueError):
            check.verify(data)
        for variant, case, field, value in [
            ("single", "omitted", "status", True),
            ("suite", "blanket", "error", "Launch failed"),
            ("stable", "original", "verified", False),
            ("stock", "corrected", "mode", "eager"),
            ("stock", "original", "kernel", "0000000"),
            ("single", "restored", "source", "0" * 64),
        ]:
            with self.subTest(case=case, field=field), self.assertRaises(ValueError):
                data = deepcopy(self.report)
                data["decisions"][variant][case][field] = value
                check.verify(data)

    def test_cli_did_not_reach_verification(self):
        for out, log in [
            ("", "Kernel not loaded"),
            ("{}", check.ERROR),
            ("", check.ERROR + " in initialization"),
            ("", check.MARK + "{}\n" + check.ERROR),
        ]:
            with self.subTest(log=log), self.assertRaises(ValueError):
                check.receipt("omitted", 1, out, log)


if __name__ == "__main__":
    unittest.main()
