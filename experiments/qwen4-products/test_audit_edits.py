"""Negative controls and exact span decisions, with no GPU or checkpoint."""

import copy
import random
import unittest
from collections import Counter

import audit_edits as audit
import edit_plan as plan


class Checks(unittest.TestCase):
    def test_balanced(self):
        requests = plan.pairs()
        order = plan.order()
        self.assertEqual(order, order[::-1])
        self.assertEqual(len(order), 72)
        self.assertEqual(Counter(order), Counter(plan.proof_order() * 2))
        for phase in plan.CATEGORIES:
            for pos in range(3):
                rows = [r for i, r in order[pos:36:3] if requests[i][1] == phase]
                self.assertCountEqual(rows, plan.RULES)

    def test_overlap_repeats_and_final_window(self):
        self.assertEqual(audit.overlap([3] * 9, [3] * 8), [2, 2])
        self.assertEqual(audit.overlap(list(range(10)), list(range(2, 10))), [1, 3])
        self.assertEqual(audit.overlap([10], []), [0, 0])

    def test_clocks_preserve_nanoseconds_and_ties(self):
        self.assertEqual(audit.seconds(1_000_000_001), "1.000000001")
        self.assertEqual(audit.seconds(199_999_999_999), "199.999999999")
        for n in range(9):
            scale = 10 ** (9 - n)
            for q in (101, 102):
                middle = q * scale + scale // 2
                self.assertEqual(
                    audit.same_round(middle, middle - 1, n), int(q % 2 == 0)
                )
                self.assertEqual(
                    audit.same_round(middle, middle + 1, n), int(q % 2 == 1)
                )
                self.assertEqual(audit.same_round(middle - 1, middle + 1, n), 0)
        self.assertEqual(audit.same_round(13_468_945_928, 13_469_394_537, 3), 1)
        self.assertEqual(audit.same_round(13_468_945_928, 13_469_394_537, 4), 0)
        with self.assertRaises(ValueError):
            audit.paired_times(None, None, None, "index")

    def test_match_and_ties(self):
        source = list(range(1000))
        for n, width in (
            (4, 15),
            (12, 31),
            (29, 63),
            (60, 127),
            (160, 255),
            (384, 511),
        ):
            self.assertEqual(
                audit.match(source, source, n, 620, 1024, "code"),
                (n, source[n : n + width]),
            )
        self.assertEqual(
            audit.match(source, source, 398, 800, 128, "code"), (398, source[398:525])
        )
        self.assertIsNone(audit.match(source, source, 3, 800, 1024, "code"))
        self.assertIsNone(audit.match(source, source, 5, 800, 1024, "prompt"))
        self.assertEqual(
            audit.match(source, source, 33, 800, 1024, "prompt"), (33, source[33:160])
        )
        prompt = source[:70] + [248044] + source[:51] + [451, 502, 802] * 21
        self.assertIsNone(audit.match(prompt, source, 48, 128, 1024, "code"))
        self.assertIsNone(audit.match(prompt, source, 68, 128, 1024, "code"))
        self.assertIsNone(audit.match(prompt, prompt, 72, 128, 1024, "code"))

    def test_first_mismatch(self):
        source = list(range(200))
        x = {"ids": source[:9] + [500], "prompt": source}
        rows = [[2, 2, 2, 0, None], [15, 15, 5, 14, 4]]
        result = audit.verify_history(x, rows, "bf16", "code")
        self.assertEqual(result["accepted_input"], 5)
        self.assertEqual(result["verified_rows"], 19)
        self.assertEqual(result["discarded_rows"], 10)
        self.assertEqual(result["discarded_input"], 10)
        self.assertEqual(result["long_drafted"], 0)
        with self.assertRaisesRegex(ValueError, "Invalid input"):
            audit.verify_history(x, rows, "bf16", "answer")
        for field, value in [(2, 4), (3, 0), (4, None), (4, 5)]:
            changed = copy.deepcopy(rows)
            changed[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.verify_history(x, changed, "bf16", "code")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.verify_history(x, rows[:1], "bf16", "code")
        with self.assertRaisesRegex(ValueError, "first mismatch"):
            audit.verify_history(
                {"ids": source[:10], "prompt": source}, rows, "bf16", "code"
            )

    def test_discarded_block_rows_exclude_last_selected_token(self):
        source = list(range(900))
        # Commit a long output prefix before the input proposal. The
        # synthetic history checks accounting without executing a model.
        for take in (0, 20, 255):
            x = {"ids": source[: 160 + take] + [1800], "prompt": source}
            trace = [[7, 7, 7, 0, None]] * 19 + [
                [6, 6, 6, 0, None],
                [255, 255, take, 254, 160],
            ]
            result = audit.verify_history(x, trace, "bf16", "code")
            self.assertEqual(
                result, audit.verify_history(x, trace, "bf16", "code", capacity=512)
            )
            for cap in (128, 64, 512.0, 2048):
                with self.subTest(cap=cap), self.assertRaises(ValueError):
                    audit.verify_history(x, trace, "bf16", "code", capacity=cap)
            self.assertEqual(result["verified_rows"], 159 + 256)
            self.assertEqual(result["long_drafted"], 255)
            self.assertEqual(result["long_accepted"], take)
            self.assertEqual(result["discarded_rows"], 255 - take)
            self.assertEqual(result["empty_input"], int(take == 0))

    def test_random_guesses_boundaries(self):
        rng = random.Random(215)
        for _ in range(64):
            source = [rng.randrange(0, 2048) for _ in range(1300)]
            n = rng.randrange(4, 640)
            budget = rng.randrange(7, 700)
            start, piece = audit.match(source, source, n, budget, 1024, "code")
            self.assertEqual(start, n)
            self.assertEqual(piece, source[n : n + len(piece)])
            self.assertLessEqual(len(piece), budget)
            self.assertIn(len(piece), [7, 15, 31, 63, 127, 255, 511])


if __name__ == "__main__":
    unittest.main()
