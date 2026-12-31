"""Detect false attribution and broken replay controls without a GPU."""

import unittest
from copy import deepcopy

import profile_hf_prompts as p


def records(i):
    result = []
    for mode in p.schedule(i):
        base = 20000 if mode == "direct" else 25000
        result.append(
            {
                "policy": mode,
                "id": 10,
                "profile": {
                    "calls": 1025,
                    "kernel_ns": base + 50,
                    "by_name": {"projection": [1024, base], mode: [1, 50]},
                },
            }
        )
    return result


class Attribution(unittest.TestCase):
    def test_sum(self):
        for i in p.WORKERS:
            rows = records(i)
            result = p.compare(rows, i)
            self.assertEqual((result["direct_ns"], result["graph_ns"]), (20050, 25050))
            self.assertEqual(
                result["delta_ns"], {"projection": 5000, "graph": 50, "direct": -50}
            )
            self.assertEqual(
                result["changed_calls"], {"graph": [0, 1], "direct": [1, 0]}
            )
            self.assertRaises(ValueError, p.compare, rows, 3 - i)
            self.assertRaises(ValueError, p.compare, rows[1:], i)
        self.assertRaises(ValueError, p.schedule, True)

    def test_invalid(self):
        for key, value in (
            ("kernel_ns", 20049),
            ("calls", True),
            ("calls", 12),
            ("by_name", {"untrusted/path": [1025, 20050]}),
            ("by_name", {"projection": [1025, 20050]}),
            ("by_name", {"projection": [1024, 20000], "direct": [True, 50]}),
        ):
            rows = deepcopy(records(0))
            rows[0]["profile"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.compare(rows, 0)


if __name__ == "__main__":
    unittest.main()
