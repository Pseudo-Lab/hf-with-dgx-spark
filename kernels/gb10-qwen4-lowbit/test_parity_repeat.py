"""Replicas may have different timings but must have the same full answers."""

from copy import deepcopy
import unittest

import parity_repeat_check as study


class Independent(unittest.TestCase):
    def setUp(self):
        self.a = {
            "verified": "A",
            "matrices": [
                {"encode_ns": 1, "stores": {"wide3": {"sha256": "w", "ns": 3}}}
            ],
            "passes": [{"answers": [{"cache": "c", "scores": "s"}], "runs": [10]}],
        }
        self.b = deepcopy(self.a)
        self.b.update(verified="B")
        self.b["passes"][0]["runs"] = [9]
        self.b["matrices"][0]["encode_ns"] = 5
        self.b["matrices"][0]["stores"]["wide3"]["ns"] = 4

    def test_clocks(self):
        study.compare(self.a, self.b)
        with self.assertRaises(ValueError):
            study.compare(self.a, self.a)

    def test_cache(self):
        self.b["passes"][0]["answers"][0]["cache"] = "other"
        with self.assertRaises(ValueError):
            study.compare(self.a, self.b)

    def test_store(self):
        self.b["matrices"][0]["stores"]["wide3"]["sha256"] = "other"
        with self.assertRaises(ValueError):
            study.compare(self.a, self.b)


if __name__ == "__main__":
    unittest.main()
