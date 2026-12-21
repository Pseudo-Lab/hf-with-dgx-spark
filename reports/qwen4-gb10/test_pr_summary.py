"""Regression cases for the fast PR cross-check."""

import unittest

import pr_summary as brief


class Summary(unittest.TestCase):
    def setUp(self):
        self.ref = brief.read("holdout/reference")["results"]
        trial = brief.read("attn-proj-evaluation/rust")
        self.clock, self.proof = trial["timed"], trial["full"]

    def timed(self):
        return brief.elapsed(self.ref, self.clock, self.proof)

    def test_match(self):
        self.assertEqual(round(self.timed(), 2), 400.34)
        self.assertEqual(brief.changes(self.ref, self.ref), (306, 0, 0, 450))

    def test_correct_token_ids_do_not_prove_logits(self):
        self.proof[21]["logits_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Logit proof"):
            self.timed()

    def test_same_correctness_count_can_hide_a_swap(self):
        alt = [dict(x) for x in self.ref]
        for outcome in (True, False):
            row = next(
                b for a, b in zip(self.ref, alt, strict=True) if a["correct"] == outcome
            )
            row["correct"] = not outcome
            row["output_sha256"] = "0" * 64
        self.assertEqual(brief.changes(self.ref, alt), (306, 1, 1, 448))

    def test_missing_measurement(self):
        self.clock.pop()
        with self.assertRaises(ValueError):
            self.timed()

    def test_time_reversal(self):
        self.clock[-1]["total_ns"] = 0
        with self.assertRaisesRegex(ValueError, "Time order"):
            self.timed()

    def test_different_question(self):
        self.clock[4]["ids_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Timed sequence"):
            self.timed()
        with self.assertRaisesRegex(ValueError, "Different questions"):
            brief.changes(self.ref, self.ref[::-1])

    def test_changed_answer(self):
        self.clock[2]["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Timed sequence"):
            self.timed()


if __name__ == "__main__":
    unittest.main()
