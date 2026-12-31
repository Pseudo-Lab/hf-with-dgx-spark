"""CPU-only tests of W2/W3 experiment boundaries and hashes."""

import copy
import unittest

import evidence as ev
import ple_fit_check as check


def trial(n, bits, signed, order):
    entries = dict.fromkeys(check.KEYS, "2" * 64)
    return {
        "rows": n,
        "config": check.config(bits, signed),
        "packed": entries,
        "runs": [
            {
                "arm": a,
                "calls": check.calls(n, bits, signed, a),
                "digest": ev.fingerprint(entries),
                "ns": 10 - (a == "D"),
            }
            for a in order
        ],
    }


class Audit(unittest.TestCase):
    def test_lane_transition(self):
        # The low bits of the state hold the newest symbol. A direct
        # slice of the previous W2 byte would swap the two symbols.
        mismatched = 0
        for bits in (2, 3):
            for low in range(256):
                for high in range(16 if bits == 3 else 1):
                    previous = 0
                    for i in range(4):
                        s = ((low >> (2 * i)) & 3) | (((high >> i) & 1) << 2)
                        previous = ((previous << bits) | s) & 15
                    penultimate = ((low >> 4) & 3) | (high & 4)
                    final = (low >> 6) | ((high >> 1) & 4)
                    self.assertEqual(previous, ((penultimate << bits) | final) & 15)
                    if bits == 2 and previous != low >> 4:
                        mismatched += 1
        self.assertEqual(mismatched, 192)

    def test_launch_count(self):
        n = check.tables.BLOCK
        self.assertEqual(
            check.calls(n, 2, True, "D"),
            {
                "fit": {"trellis2_first": 10, "trellis2_pos": 5, "trellis2_neg": 5},
                "search": {"survivor_ple2": 20},
            },
        )
        self.assertEqual(
            check.calls(128, 3, False, "B"),
            {"fit": {"trellis_first": 1, "trellis_pos": 1}, "search": {}},
        )
        self.assertEqual(
            check.calls(n, 3, True, "C"), {"fit": {}, "search": {"survivor_ple3": 20}}
        )

    def test_rounds(self):
        self.assertEqual(len(check.ORDER), 16)
        block = [check.ORDER[i : i + 4] for i in range(0, 16, 4)]
        self.assertTrue(all(sorted(group) == list("ABCD") for group in block))
        self.assertTrue(
            all(sorted(group) == list("ABCD") for group in zip(*block, strict=True))
        )
        for i in range(4):
            self.assertEqual(set(check.rotation(i)), set(check.FACTORS))
        self.assertEqual([check.order(i) for i in range(4)], ["AD", "DA", "DA", "AD"])
        out = check.paired([{"A": 8, "D": 4}, {"A": 10, "D": 5}, {"A": 2, "D": 3}])
        self.assertEqual(out["d_faster"], 2)
        self.assertEqual(out["a_over_d"], 20 / 12)
        self.assertEqual(out["median_ratio"], 2)
        self.assertEqual(out["omit_one_range"], [10 / 7, 2])

    def test_corruption(self):
        n = check.tables.CHUNK
        original = trial(n, 2, True, "AD")
        self.assertEqual(check.verify(original, n, 2, True, "AD"), {"A": 10, "D": 9})
        for key, value in (
            ("ns", True),
            ("ns", 0),
            ("digest", "f" * 64),
            ("arm", "B"),
            ("calls", {}),
        ):
            payload = copy.deepcopy(original)
            payload["runs"][1][key] = value
            with self.assertRaises(ValueError):
                check.verify(payload, n, 2, True, "AD")
        with self.assertRaises(ValueError):
            check.verify(original, n, 2, False, "AD")
        with self.assertRaises(ValueError):
            check.verify(original, n, 3, True, "AD")
        with self.assertRaises(ValueError):
            check.verify(original, n, 2, True, "DA")
        original["packed"]["scale"] = "3" * 64
        with self.assertRaises(ValueError):
            check.verify(original, n, 2, True, "AD")


if __name__ == "__main__":
    unittest.main()
