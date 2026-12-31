"""Check cluster identity, two-sided tails, ties and Holm correction."""

import copy
import itertools
import unittest
from fractions import Fraction

import quant_family as study


class Matched(unittest.TestCase):
    def test_exhaustive(self):
        for deltas in ([0], [1, 2, -1], [2, -2, 1, -1, 1], [-2, 0, 1, -1, 1, -2, -2]):
            n = 0
            for flags in itertools.product((1, -1), repeat=len(deltas)):
                x = sum(d * y for d, y in zip(deltas, flags, strict=True))
                n += abs(x) >= abs(sum(deltas))
            self.assertEqual(study.exact(deltas), Fraction(n, 2 ** len(deltas)))
        self.assertEqual(study.exact([1, 1]), Fraction(1, 2))
        self.assertEqual(study.exact([2]), 1)
        for bad in ([], [3], [True], [-2, 1.5]):
            with self.assertRaises(ValueError):
                study.exact(bad)

    def test_step_down(self):
        f = Fraction(1, 100)
        self.assertEqual(
            study.holm([3 * f, f, 2 * f, 3 * f, Fraction(1, 2)]),
            [9 * f, 5 * f, 8 * f, 9 * f, Fraction(1, 2)],
        )
        self.assertEqual(study.holm([Fraction(1), Fraction(3, 4)]), [1, 1])
        with self.assertRaises(ValueError):
            study.holm([Fraction(2)])

    def test_pair(self):
        cases = [["kmmlu", "cs", i] for i in range(250)] + [
            [lang, lang, i] for lang in ("ko", "en") for i in range(100)
        ]
        keys = list(study.groups(cases))
        ref = [[0, 0, 0, 1, 1] for _ in cases]
        alt = copy.deepcopy(ref)
        for i in (252, 352):
            alt[i] = [1, 1, 1, 3, 1]
        stats, p = study.compare(keys, ref, alt)
        self.assertEqual((stats["gained"], stats["clusters"]["2"], p), (2, 1, 1))
        alt[352] = ref[352]
        alt[0] = [1, 1, 1, 3, 1]
        self.assertEqual(study.compare(keys, ref, alt)[1], Fraction(1, 2))
        for bad in ([0, 1, 1, 1, 1], [1, 0, 1, 1, 1], [True, 1, 1, 1, 1]):
            with self.assertRaises(ValueError):
                study.compare(keys, ref, [bad] + alt[1:])
        for bad in (
            cases[:-1],
            cases[:-1] + [cases[-2]],
            cases[:-1] + [["en", "en", 499]],
        ):
            with self.assertRaises(ValueError):
                list(study.groups(bad))

    def test_family(self):
        data = study.panel.collect(extended=True)
        d = study.audit(data)
        self.assertEqual((d["tests"], d["clusters"], d["rows"]), (17, 350, 450))
        self.assertTrue(all(row["reference"] == 306 for row in d["effects"].values()))
        with self.assertRaises(ValueError):
            study.audit(
                data
                | {"runs": [item for item in data["runs"] if item["key"] != "mix2"]}
            )
        with self.assertRaises(ValueError):
            study.audit(data | {"runs": data["runs"] + [data["runs"][0]]})


if __name__ == "__main__":
    unittest.main()
