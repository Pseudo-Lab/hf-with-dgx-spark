"""Standard-library checks for integer ties and coverage, no CUDA required."""

import unittest
from itertools import chain

import gate_round_check as gate
import singleton_round_check as study


class TestSingleton(unittest.TestCase):
    def test_signed_half(self):
        for sign, y, z in ((1, 1, 0), (-1, -32767, -32768)):
            terms = (2, 1, -2, 65536)
            self.assertEqual(gate.edge_value(sign, terms, fused=True), y)
            self.assertEqual(gate.edge_value(sign, terms, fused=False), z)

    def test_words(self):
        ref = list(chain.from_iterable(gate.values(True)))
        old = list(chain.from_iterable(gate.values(False)))
        check = study.differences
        self.assertGreater(check(old, ref, True, 1024, after=False), 0)
        self.assertEqual(check(ref, ref, True, 1024, after=True), 0)
        for a, b in ((ref[:-1], ref), (ref, old), ([1] * 96, ref), (old, ref)):
            with self.assertRaises(ValueError):
                check(a, b, True, 2048, after=True)

    def test_digest(self):
        h = "0" * 64
        ref = [0, h]
        self.assertEqual(
            study.differences([3, "1" * 64], ref, False, 1024, after=False), 3
        )
        for row in ([1, h], [0, "1" * 64], [False, h], [9999, "1" * 64], [0, "x"]):
            with self.assertRaises(ValueError):
                study.differences(row, ref, False, 1024, after=False)

    def test_symbols(self):
        self.assertEqual(study.symbols(False) - study.symbols(True), {"w3_one_down"})
        for before in (False, True):
            pairs = {
                f"{kind}_one_{side}"
                for k, side in ((2048, "up"), (512, "down"))
                for name in study.TYPES
                for kind in study.methods(name, k, before)[1]
            }
            self.assertEqual(pairs, study.symbols(before))


if __name__ == "__main__":
    unittest.main()
