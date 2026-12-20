"""Independent fixed-point, enumeration and aggregate tests."""

import itertools
import random
import unittest
from collections import Counter
from fractions import Fraction

import lane_reductions as r


def brute(x, y):
    if len(x) == 1:
        yield x[0], y[0]
        return
    for j in range(1, len(x)):
        for a, b in brute(x[:j], y[:j]):
            for c, d in brute(x[j:], y[j:]):
                yield int(r.prior.rn(a + c)), int(r.prior.rn(b + d))


class ReductionTests(unittest.TestCase):
    def test_units(self):
        for i in range(65536):
            if i & 0x7F80 == 0x7F80:
                with self.assertRaises(ValueError):
                    r.units(i)
            else:
                self.assertEqual(r.units(i) * 2.0**-133, r.prior.value(i << 16))
        for invalid in (-1, False, 128.0, 65536):
            with self.assertRaises(ValueError):
                r.units(invalid)

    def test_round(self):
        self.assertEqual(r.binary32(1 << 116), 0)
        self.assertEqual(r.binary32(3 << 116), 1 << 118)
        self.assertEqual(r.binary32(5 << 116), 1 << 118)
        self.assertEqual(r.binary32((1 << 24) + 1, 133), 1 << 24)
        self.assertEqual(r.binary32((1 << 24) + 3, 133), (1 << 24) + 4)
        self.assertEqual(r.binary32((1 << 25) - 1, 133), 1 << 25)
        with self.assertRaises(ValueError):
            r.binary32(1 << (266 + 128))
        g = random.Random(173)
        for i in range(1024):
            k = g.randint(-266, 87)
            x = g.getrandbits(37) << (266 + k)
            self.assertEqual(r.binary32(x) * 2.0**-266, r.prior.rn(x * 2.0**-266))

    def test_terms(self):
        # Cross-check with independent exact rationals and packed floats.
        raw = [0, 0x8000, 0x3E00, 1, 0x4030, 0x3F81, 0xB6CF, 0x405B]
        grid = [[0, 0x8001, 0xBFF1 + i, 0x3F82 + i] for i in range(16)]
        exact, fp = r.terms(raw, grid)

        def bf(w):
            return Fraction(r.prior.value(w << 16))

        rn = r.prior.rn
        for row, num, terms in zip(grid, exact, fp, strict=True):
            errors = [min(abs(bf(a) - bf(z)) for z in row) for a in raw]
            self.assertEqual(num, Fraction(1 << 266) * sum(z * z for z in errors))
            self.assertEqual(
                [e * 2.0**-266 for e in terms], [rn(rn(v) ** 2) for v in errors]
            )

    def test_trees(self):
        # Uneven terms so tie, strict and changed counts can differ.
        def check(a, b, ordered):
            n = len(a)
            raw = Counter()
            for order in [range(n)] if ordered else itertools.permutations(range(n)):
                raw.update(brute([a[i] for i in order], [b[i] for i in order]))
            if not ordered:
                raw = Counter({k: q // (2 ** (n - 1)) for k, q in raw.items()})
            unit = 1 << 266
            d = r.distribution(
                [t * unit for t in a], [t * unit for t in b], ordered=ordered
            )
            self.assertEqual(
                d, Counter({(a * unit, b * unit): q for (a, b), q in raw.items()})
            )
            if not ordered:
                self.assertEqual(
                    r.bounds([t * unit for t in a]), (min(d)[0], max(d)[0])
                )

        for n in range(1, 7):
            for ordered in (True, False):
                check([2**24, 1, 1, 1, 5, 2][:n], [1, 3, 2**24, 2, 2, 2][:n], ordered)

    def test_ties(self):
        self.assertEqual(r.total(8, False), 135135)
        self.assertEqual(r.total(8, True), 429)
        terms = [[1 << 266] * 8] * 2
        for s, t in ((0, 1), (1, 0)):
            d = r.counts(s, t, terms, False)
            self.assertEqual(d["changed"], int(s > t) * 135135)
            self.assertEqual(d["tie"], 135135)
        d = {"serial_lower": 10, "tree_lower": 319, "tie": 100, "changed": 319}
        r.verify_counts(d, True, 0, 1)
        r.verify_counts(d | {"changed": 419}, True, 1, 0)
        for bad in [{"changed": 1}, {"tie": 99}, {"serial_lower": 10.0}]:
            with self.assertRaises(ValueError):
                r.verify_counts(d | bad, True, 0, 1)

    def test_report(self):
        d = r.ev.read(r.OUT)
        refs = r.references(r.ev.OUT.parent, False)
        self.assertIs(r.audit(d, refs), d)
        for key in ("exact", "tree", "serial", "input"):
            with self.assertRaises(ValueError):
                r.audit([d[0] | {key: None}] + d[1:], refs)
        bad = d[0]["fixed"].copy()
        bad["changed"] += 1
        with self.assertRaises(ValueError):
            r.audit([d[0] | {"fixed": bad}] + d[1:], refs)


if __name__ == "__main__":
    unittest.main()
