"""Compare vectorized QSA byte counting with literal masks, including padding."""

import unittest

import check_hf_qsa_activity as c
import numpy as np


def direct(mask, p):
    # Enumerate scheduled CTAs and 128-key tiles in Python.
    n, words = mask.shape
    bins = [0] * 5
    quarters = empty = 0
    for start in range(0, 128 * words, p):
        for col in range(1 + start // 128):
            selected = 0
            for row in range(start, min(n, start + p)):
                selected |= int(mask[row, col]) & 0xFFFFFFFF
            quarters += selected.bit_count()
            empty += int(selected == 0)
            for group in range(4):
                v = (selected >> (8 * group)) & 255
                bins[len({i // 2 for i in range(8) if v & (1 << i)})] += 1
    return {"bins": bins, "quarters": quarters, "empty_words": empty}


class CausalMasks(unittest.TestCase):
    def test_literal(self):
        rng = np.random.default_rng(407)
        for n in (1, 2, 3, 125, 127, 128, 129, 257, 513, 2176, 2301):
            mask = rng.integers(
                -(1 << 31), 1 << 31, size=(n, (n + 127) // 128), dtype=np.int32
            )
            mask[::3, 1:] = 0
            for p in (2, 4):
                self.assertEqual(c.histogram(mask, p), direct(mask, p))
        for x in (mask[:, ::2], mask.astype(np.int64), mask[::-1]):
            with self.assertRaises(ValueError):
                c.histogram(x, 2)

    def test_capacity(self):
        n = 32768
        for byte in (0, -1):
            mask = np.full((n, n // 128), byte, dtype=np.int32)
            for p in (2, 4):
                part = c.histogram(mask, p)
                count = c.expected(n, p)
                self.assertEqual(part["bins"][4 if byte else 0], count * 4)
                self.assertEqual(part["quarters"], count * 32 if byte else 0)
                self.assertEqual(part["empty_words"], 0 if byte else count)


if __name__ == "__main__":
    unittest.main()
