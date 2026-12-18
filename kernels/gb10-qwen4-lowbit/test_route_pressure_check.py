import unittest
from collections import Counter
from unittest.mock import patch

import route_pressure_check as r


class TestRoutePressure(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            r.jobs(bytes([7, 3, 3, 0, 5, 6, 9, 2]))
        with self.assertRaisesRegex(ValueError, "Truncated routing"):
            r.per_step(b"a", b"")
        with self.assertRaisesRegex(ValueError, "Not all"):
            r.per_step(bytes(511 * 40 * 32 * 8), bytes(511 * 40 * 4))
        with self.assertRaisesRegex(ValueError, "Noncanonical"):
            r.pattern([1] * 512)
        with self.assertRaisesRegex(ValueError, "Noncanonical"):
            r.pattern([False] * 512)

    def test_grouping(self):
        # Two occurrences per layer at exactly 32 users require two jobs
        # per expert. A trailing odd step cannot be lost.
        data = bytes(range(8)) * 32 * 3
        with patch.object(r, "LAYERS", 1), patch.object(r, "STEPS", 3):
            a = r.bundles(data, 2)
            self.assertEqual(
                (a["groups"], a["jobs"], a["overflow"], a["last"]), (2, 24, 8, 8)
            )
            hist = r.per_step(data, b"\xff" * 12)["histograms"]
            self.assertEqual(hist, [[248] + [0] * 31 + [8]] * 3)
            reference = r.simulate(data, [list(range(4))] * 32, 4, 1)
            self.assertEqual(reference["max_jobs"], 24)
            self.assertEqual(reference["rounds"], 3)
            self.assertEqual(reference["proposed"], 0)
        self.assertEqual(r.jobs(bytes(range(8)) * 2), Counter({i: 2 for i in range(8)}))

    def test_causal(self):
        self.assertEqual(r.predict("abcdbcd", 3, 2), "bcd")
        self.assertEqual(r.predict("abcd", 2, 1), "")
        self.assertEqual(r.predict("abtabxabyab", 2, 2), "ya")
        self.assertEqual(r.predict("abcdabcd", 3, 4), "abc")
        with patch.object(r, "STEPS", 7):
            self.assertEqual(
                list(r.timeline("abababab", 4, 2)),
                [(0, 1, 1), (1, 1, 1), (2, 1, 1), (3, 3, 3), (6, 1, 1)],
            )
            self.assertEqual(list(r.timeline("ababxaby", 4, 2))[3], (3, 1, 3))

    def test_byte_model(self):
        self.assertEqual(r.BYTES, 1228800)
        self.assertEqual(r.payload(10, 1, 122880)["effective_gb_s"], 100)
        with self.assertRaises(ValueError):
            r.payload(1, 1, 0)


if __name__ == "__main__":
    unittest.main()
