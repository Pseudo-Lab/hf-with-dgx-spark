"""The proposed lookahead is capped by remaining room and the first error."""

import unittest

import dflux_public_check as c


class Public(unittest.TestCase):
    def test_counts(self):
        events = [[3, 2], [1, 1], [2, 2]]
        encoded = c.encode(events)
        # Four free positions starting at the second block, only two at the third.
        report = c.counts("B", encoded, "020402", 9)
        self.assertEqual(report["matching_beyond_width"], 3)
        self.assertEqual(report["width_limited"], 1)
        self.assertEqual(report["accepted"], 5)
        self.assertEqual(report["blocks"], 3)

    def test_falsified(self):
        old = c.encode([[3, 2], [1, 1], [2, 2]])
        for code, other in (
            (old, "030402"),
            (old, "020502"),
            (old, "020403"),
            (old, "0204"),
            (old, "020401"),
            ("421122", "020402"),
            (old + "10", "02040200"),
            (old, "02 04 02"),
        ):
            with self.subTest(code=code, other=other), self.assertRaises(ValueError):
                c.counts("B", code, other, 9)

    def test_reference(self):
        old = c.ev.read(c.ROOT / "draft-public" / "channel4.json")
        values = c.old_events(old)
        self.assertEqual(len(values), 24)
        result = c.add([c.counts("A", v) for v in values])
        self.assertEqual(
            result, {"accepted": 7608, "proposed": 12957, "blocks": 4643, "tail": 13}
        )
        with self.assertRaises(ValueError):
            c.counts("A", values[0], "00")


if __name__ == "__main__":
    unittest.main()
