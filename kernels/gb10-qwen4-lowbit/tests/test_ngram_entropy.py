"""Check row-history reduction, prefix costs, and the recorded cache."""

import json
import math
import sys
import unittest
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ngram_entropy as n


class Entropy(unittest.TestCase):
    def setUp(self):
        self.d = json.loads(n.RECORD.read_text())

    def test_folds(self):
        a, b = n.check(self.d)
        self.assertEqual(sum(a), 10240229376)
        self.assertEqual(sum(b), sum(a))
        rates = n.rates(n.reduce_history(a, 512), n.reduce_history(b, 512))
        self.assertAlmostEqual(rates[0], 2.965367894, places=8)
        self.assertGreater(rates[1], 2.999)

    def test_exact_context(self):
        flat = [0] * n.BINS
        for first in range(8):
            # The low bit of previous-previous, the last code, then this code.
            flat[first * 64 + 6 * 8 + 3] = 1
        result = n.reduce_history(flat, 16)
        self.assertEqual((result[6][3], result[14][3]), (4, 4))
        self.assertEqual(n.reduce_history(flat, 1)[0][3], 8)
        self.assertEqual(n.reduce_history(flat, 4)[2][3], 8)
        self.assertEqual(sum(map(sum, result)), 8)

    def test_costs(self):
        self.assertEqual(n.rates([[1] * 8], [[1] * 8]), (3.0, 3.0))
        prob = [24, 8, 4, 2, 1, 1, 1, 1]
        sizes = n.lengths(prob)
        self.assertEqual(sizes[0], 1)
        self.assertEqual(sum(2**-k for k in sizes), 1)
        # Scoring a rare symbol uses the training frequencies.
        cross, rate = n.rates([prob], [[0] * 7 + [1]])
        self.assertAlmostEqual(cross, math.log2((sum(prob) + 4) / 1.5))
        self.assertEqual(rate, sizes[-1])

    def test_bad_counts(self):
        self.d["folds"][0][0] += 1
        self.d["folds"][0][1] -= 1
        self.assertRaises(ValueError, n.check, self.d)

    def test_bad_file(self):
        self.d["sha256"]["cache"] = "0" * 64
        self.assertRaises(ValueError, n.check, self.d)
        self.assertRaises(ValueError, n.aggregate, b"")


if __name__ == "__main__":
    unittest.main()
