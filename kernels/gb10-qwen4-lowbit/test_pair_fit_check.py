"""Reject accidental training on an evaluation panel or a different pair table."""

import hashlib
import unittest

import pair_fit_check as c


class Selection(unittest.TestCase):
    def test_seeds(self):
        rows = [
            [step, 0.1 / (i + 1), 0.04 + (i - 2) ** 2 / 100]
            for i, step in enumerate(c.STEPS)
        ]
        trials = {
            key: {
                "step": c.STEPS[2],
                "sha256": hashlib.sha256(key.encode()).hexdigest(),
                "loss": rows,
            }
            for key in c.STARTS
        }
        self.assertEqual(
            c.rank(trials), {"seed": c.STARTS[0], "step": 4, "screen": 0.04}
        )
        trials["rotation"]["step"] = c.STEPS[-1]
        with self.assertRaisesRegex(ValueError, "screening"):
            c.rank(trials)
        trials.pop("rotation")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            c.rank(trials)

    def test_words(self):
        for bits in c.BITS:
            n = 1 << (2 * bits)
            raw = (b"\0\x3f" * (n * 2) + b"\0\xbf" * (n * 2)) * 8
            self.assertEqual(c.centers(bits, raw.hex()), raw)
            for bad in (
                raw[:-2],
                raw + b"\0",
                raw[:-1] + b"\x3f",
                b"\xff\xff" + raw[2:],
            ):
                with self.assertRaises(ValueError):
                    c.centers(bits, bad.hex())

    def test_comparison(self):
        base = [[2.0, 1.0, 1.0, 8, 0, 0]] * 80
        values = [[2.0, 0.5, 1.5]] * 80
        self.assertEqual(c.compare(values, base), {"improved": 80, "fraction": 0.5})
        values[7] = [1.0, 0.25, 0.75]
        with self.assertRaisesRegex(ValueError, "weights"):
            c.compare(values, base)
        with self.assertRaisesRegex(ValueError, "80 matrices"):
            c.compare(values[:-1], base)


if __name__ == "__main__":
    unittest.main()
