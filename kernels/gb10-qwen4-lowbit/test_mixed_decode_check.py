"""Fail closed on swapped graph order, proof mismatches and incomplete timing pairs."""

import unittest
from copy import deepcopy

import evidence as ev
import mixed_decode_check as check


class TestDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = check.cache.stock(check.OUT.parent)
        cls.ref = ev.read(check.OUT.parent / "expert-cache" / "expert4" / "reload.json")
        cls.rows = []
        for i, (proof, sample) in enumerate(
            zip(cls.ref["proof"], cls.ref["run"]["timed"], strict=True)
        ):
            row = deepcopy(sample)
            events = row.pop("events")
            stamp = check.checks(proof, events)
            cls.rows.append(
                {
                    "tag": sample["tag"],
                    "checked": {arm: stamp.copy() for arm in check.ARMS},
                    "runs": [
                        dict(row, arm=arm, schedule=ev.fingerprint(events))
                        for arm in check.sequence(i)
                    ],
                }
            )

    def checked(self, rows):
        return check.validate_rows(rows, self.stock, self.ref)

    def test_equal_and_known_change(self):
        data = check.comparison(self.checked(self.rows))
        self.assertEqual(data["combined"]["unrolled"]["requests"], 48)
        self.assertEqual(data["combined"]["all_tok_s"], 0)
        self.assertEqual(data["paired"]["decode_tok_s"]["pair_wins"], 0)
        slower = deepcopy(self.rows)
        for block in slower:
            for r in block["runs"]:
                if r["arm"] == "unrolled":
                    for k in ("first_ns", "last_ns", "total_ns"):
                        r[k] *= 2
        data = check.comparison(self.checked(slower))
        self.assertEqual(data["combined"]["all_tok_s"], -50)
        self.assertEqual(data["paired"]["decode_tok_s"]["prompt_pct"], [-50] * 12)
        self.assertEqual(data["paired"]["all_tok_s"]["omit_prompt_pct"], [-50] * 12)

    def test_capture(self):
        for arm in check.ARMS:
            self.assertEqual(len(check.calls([128, 40] * 40, arm)), 720)
            self.assertEqual(len(check.calls([0, 8] * 40, arm)), 360)
            self.assertEqual(check.calls([256, 0] * 40, arm), [])
            for i in range(12):
                self.assertNotEqual(check.sequence(i)[0], check.sequence(i + 12)[0])
        baseline, changed = (check.calls([0, 8] * 40, arm) for arm in check.ARMS)
        self.assertEqual(baseline[-40:], changed[-40:])
        self.assertEqual(changed[:-40], ["mixed_unrolled_down"] * 320)
        self.assertEqual(changed[-40:], ["mixed_down"] * 40)
        with self.assertRaises(ValueError):
            check.calls([], check.ARMS[0])

    def test_negative(self):
        for key in (
            "output",
            "cache",
            "schedule",
            "tokens",
            "first_ns",
            "last_ns",
            "total_ns",
            "tag",
            "arm",
        ):
            with self.subTest(key=key):
                bad = deepcopy(self.rows)
                bad[-1]["runs"][-1][key] = 0
                with self.assertRaises(ValueError):
                    self.checked(bad)
        for key in ("schedule", "proof"):
            bad = deepcopy(self.rows)
            bad[3]["checked"]["unrolled"][key] = "0" * 64
            with self.assertRaises(ValueError):
                self.checked(bad)
        for broken in (self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                self.checked(broken)
        bad = deepcopy(self.rows)
        bad[5]["runs"].pop()
        with self.assertRaises(ValueError):
            self.checked(bad)


if __name__ == "__main__":
    unittest.main()
