"""Deliberately mix builds and clock records in the width rerun."""

import copy
import unittest

import cycle_retest_check as check


class Retest(unittest.TestCase):
    def test_rerun(self):
        a = {
            "peak": 40,
            "trials": [{"limit": 128, "trace": "a", "total_ns": 101}],
            "methods": {"128": {"struct": {"proof": "b"}}},
            "build": {"lowbit": "c"},
        }
        b = copy.deepcopy(a)
        b["trials"][0]["total_ns"] += 5
        b["peak"] += 10
        check.compare(a, b)
        with self.assertRaises(ValueError):
            check.compare(a, a | {"peak": 50})
        for change in [
            {"build": {"lowbit": "d"}},
            {"methods": {"128": {"struct": {"proof": "e"}}}},
            {"trials": [b["trials"][0] | {"limit": 256}]},
            {"trials": [b["trials"][0] | {"trace": "f"}]},
        ]:
            with self.subTest(**change), self.assertRaises(ValueError):
                check.compare(a, b | change)


if __name__ == "__main__":
    unittest.main()
