"""Independently test selectors, mask placement and timing reduction."""

import itertools
import unittest

import quint_pairs_check as c


class TestPairs(unittest.TestCase):
    def test_selectors(self):
        # Each half has its own four BF16 levels. The two halves
        # are independent, so enumerate all choices in each half.
        def lut(word, q):
            return sum(
                ((word >> (8 * ((q >> (4 * j)) & 7))) & 255) << (8 * j)
                for j in range(4)
            )

        levels = (0x8000, 0x4142, 0x0001, 0x3F01, 0, 0xFF7F, 0x8080, 0x2222)
        for tag in range(84):
            first = (tag & 1) * 0x80008000 ^ ((tag >> 1) & 1) * 0x80000000
            second = first ^ ((tag >> 2) & 1) * 0x80008000
            flip = ((tag >> 3) & 1) * 0x80008000
            masks = (first, second, first ^ flip, second ^ flip)
            for start in (0, 4):
                bank = levels[start : start + 4]
                word = sum(v << (16 * j) for j, v in enumerate(bank))
                left, right = masks[start // 2 : start // 2 + 2]
                packed = left | (right >> 8)
                self.assertEqual(
                    (left, right), (packed & 0x80008000, (packed << 8) & 0x80008000)
                )
                for sel in itertools.product(range(4), repeat=4):
                    q = sum(v << (4 * j) for j, v in enumerate(sel))
                    pair = lut(0x7654321076543210, q)
                    got = (lut(word, pair) ^ left) | (
                        (lut(word, pair >> 16) ^ right) << 32
                    )
                    expected = 0
                    for i, v in enumerate(sel):
                        sign = (
                            (tag & 1) ^ (((tag >> 1) & (start + i)).bit_count() & 1)
                        ) << 15
                        expected |= (bank[v] ^ sign) << (16 * i)
                    self.assertEqual(got, expected)

    def test_mirrors(self):
        for i in range(40):
            for _, order in c.schedule(i):
                self.assertEqual(order, order[::-1])
                self.assertEqual(sorted(order[:6]), sorted(c.NAMES))
        groups = [
            {
                str(w): {k: i + 1 for i, k in enumerate(c.NAMES)}
                for w in c.digits.WINDOWS
            }
        ] * 40
        result = c.summary(groups)
        for row in result["windows"].values():
            self.assertEqual(row["fastest"], "q48")
            self.assertEqual(row["differences"]["q48_pair16_over_q48"]["wins"], 0)
            self.assertEqual(
                row["differences"]["q48_pair16_over_q48_digits"]["speed"], 2 / 3
            )
        with self.assertRaises(ValueError):
            c.summary(groups[:-1])


if __name__ == "__main__":
    unittest.main()
