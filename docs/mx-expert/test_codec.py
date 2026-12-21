"""CPU-only tests for the offline W3/W4 codec, Python and NumPy 2."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec as mx


class CPU(unittest.TestCase):
    def test_payload(self):
        # One quartet with an independent exponent bit in each of
        # the four words read by its lane.
        for bits in (3, 4):
            for shift in (0, 7, 13):
                x = (
                    np.random.default_rng(25)
                    .integers(-64, 65, (96, 128))
                    .astype(np.float32)
                    * 2.0**-shift
                )
                x[3] *= 0
                code, scale, i, e, _ = mx.weights(x, bits)
                raw, full, s = mx.packed(code, scale, bits)
                wide, t = mx.decode_payload(raw, bits)
                self.assertEqual(raw.nbytes * 8, x.size * bits)
                np.testing.assert_array_equal(full, wide)
                np.testing.assert_array_equal(s, t)
                self.assertLessEqual(abs(i).max(), 48)
                self.assertLessEqual((scale.max(1) - scale.min(1)).max(), 2)
                self.assertTrue(np.isfinite(mx.dequant(i, e)).all())
                for row in range(96):
                    for group in range(4):
                        level = int(scale[row, group]) - 112
                        for j in range(4):
                            r = row // 32 * 32 + 8 * j + row % 8
                            start = group * 32 + 8 * (row // 8 % 4)
                            mask = 10 if bits == 3 else 9
                            bit = (
                                sum(
                                    (int(w) & mask).bit_count()
                                    for w in code[r, start : start + 8]
                                )
                                % 2
                            )
                            self.assertEqual(bit, (level >> j) & 1)

    def test_parity_cost(self):
        # Compare against an independent two-state dynamic program over
        # every legal signed digit, with group levels held fixed.
        x = (
            np.random.default_rng(453).integers(-40, 41, (32, 64)).astype(np.float32)
            / 256
        )
        for bits in (3, 4):
            _, scale, integer, e, _ = mx.weights(x, bits)
            out = mx.dequant(integer, e)
            levels = (
                [0.5, 2.0, 4.0, 6.0]
                if bits == 3
                else [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
            )
            for row in range(32):
                for pos in range(0, 64, 8):
                    target = int(scale[(pos // 8 % 4) * 8 + row % 8, pos // 32]) - 112
                    target = (target >> (row // 8)) & 1
                    unit = 2.0 ** (int(scale[row, pos // 32]) - 127)
                    loss = [0.0, float("inf")]
                    for value in x[row, pos : pos + 8]:
                        new = [float("inf")] * 2
                        for digit, level in enumerate(levels):
                            for neg in (0, 1):
                                v = level * unit * (-1 if neg else 1)
                                for prev in (0, 1):
                                    bit = prev ^ neg ^ (digit % 2)
                                    new[bit] = min(
                                        new[bit], loss[prev] + (v - float(value)) ** 2
                                    )
                        loss = new
                    observed = sum(
                        (float(x[row, j]) - float(out[row, j])) ** 2
                        for j in range(pos, pos + 8)
                    )
                    self.assertEqual(observed, loss[target])

    def test_midpoints(self):
        boundary = [0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        x = np.tile(np.asarray(boundary, np.float32), (16, 8))
        x[::2] *= -1
        code, s, i, e = mx.encode(x)
        self.assertTrue((s == 127).all())
        np.testing.assert_array_equal(code[1, :8], [0, 0, 2, 2, 4, 4, 6, 6])
        np.testing.assert_array_equal(code[0, :8], code[1, :8] | 8)
        self.assertTrue(np.signbit(mx.dequant(i, e, x)[0]).all())

    def test_exponents(self):
        v = np.arange(65536, dtype=np.uint32)
        finite = (v & 0x7F80) != 0x7F80
        x = ((v * finite) << 16).view(np.float32).reshape(128, -1)
        self.assertEqual(finite.sum(), 65280)
        _, s, i, e = mx.encode(x)
        self.assertTrue(97 <= s.min() <= s.max() <= 156)
        self.assertLessEqual(np.ptp(s, axis=1).max(), 3)
        self.assertLessEqual(abs(i).max(), 96)
        self.assertTrue(np.isfinite(mx.dequant(i, e)).all())

    def test_integer_bounds(self):
        k = 2048
        i = np.full((8, k), 96, dtype=np.int32)
        j = np.full((8, k), 48, dtype=np.int32)
        e = np.zeros((8,), dtype=np.int32)
        f = e - 3
        self.assertTrue((mx.reference((i, e), (j, f)) == k * 96 * 48 / 8).all())
        j[1, 2] = -49
        with self.assertRaises(ValueError):
            mx.reference((i, e), (j, f))
        j[1, 2] = 0
        i[4, 25] = 97
        with self.assertRaises(ValueError):
            mx.reference((i, e), (j, f))


if __name__ == "__main__":
    unittest.main()
