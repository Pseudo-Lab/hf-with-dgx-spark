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

    def test_coding_uses_all_requests(self):
        record = brief.read("products/bf16/run")

        def recalc():
            return brief.product_totals(
                "bf16", {"bf16": record}, brief.DATA / "products"
            )

        totals, marks, _ = recalc()
        self.assertEqual(totals["ns"], 220_036_625_522)
        self.assertEqual(totals["browser_ns"], 79_921_778_250)
        self.assertEqual(totals["points"], sum(row[-1] for row in marks.values()))
        self.assertEqual((totals["attempts"], totals["released"]), (9, 1))
        record["attempts"].append(record["attempts"][0])
        with self.assertRaisesRegex(ValueError, "Uncounted"):
            recalc()
        record["attempts"].pop()
        row = record["attempts"][0]
        date = row["test_ns"]
        row["test_ns"] = 0
        with self.assertRaisesRegex(ValueError, "timing"):
            recalc()
        row["test_ns"] = date
        row["raw"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source"):
            recalc()

    def test_family_extension(self):
        a, b = brief.read("../quant-family"), brief.read("../quant-expanded")
        expected = b["effects"]["mix2"]["holm"]
        self.assertEqual(brief.family_check(a, b), expected)
        with self.assertRaisesRegex(ValueError, "comparison family"):
            brief.family_check(a, a)
        row = b["effects"]["mix2"]
        row["holm"] = 0
        with self.assertRaisesRegex(ValueError, "correction"):
            brief.family_check(a, b)
        row["holm"] = expected
        row["gained"] += 1
        with self.assertRaisesRegex(ValueError, "Changed effect"):
            brief.family_check(a, b)

    def test_subjects(self):
        plan = brief.read("new-subjects/selection")
        data = {k: brief.read(f"new-subjects/{k}") for k in plan["arms"]}
        items = plan["items"]
        totals = brief.subject_totals(data, items)
        expected = brief.read("new-subjects/summary")["arms"]
        for k, (score, wins, lost, same, sec, n) in totals.items():
            row = expected[k]
            self.assertEqual(score, row["answers"]["correct"])
            self.assertEqual(
                (wins, lost, same),
                tuple(row["changes"][t] for t in ("gains", "losses", "same_ids")),
            )
            self.assertEqual(
                (sec, n), (row["rates"]["seconds"], row["rates"]["tokens"])
            )
        for block, key, reason in (
            ("timed", "output", "timing"),
            ("proof", "cache", "lossless"),
            ("proof", "logits", "lossless"),
        ):
            r = data["lossless"][block][-1]
            x = r[key]
            r[key] = None
            with self.assertRaisesRegex(ValueError, reason):
                brief.subject_totals(data, items)
            r[key] = x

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

    def test_routed(self):
        data = brief.read("mx-routed/score")
        expanded = brief.read("mx-routed/expanded")
        mtp = brief.read("mx-routed/mtp")
        evidence = brief.read("mx-routed/summary")
        a, b, c = brief.routed_times(data, expanded, mtp)
        self.assertEqual(a, evidence["reference"]["seconds"])
        self.assertEqual(b, evidence["mtp"]["scalar_seconds"])
        self.assertEqual(c, evidence["mtp"]["mtp_seconds"])
        for sample in (data["results"][0], next(c for c in data["cache"] if c)):
            prior = dict(sample)
            sample["tampered"] = True
            with self.assertRaisesRegex(ValueError, "W4 answer"):
                brief.routed_times(data, expanded, mtp)
            sample.clear()
            sample.update(prior)
        mtp["rows"].pop()
        with self.assertRaises(ValueError):
            brief.routed_times(data, expanded, mtp)


if __name__ == "__main__":
    unittest.main()
