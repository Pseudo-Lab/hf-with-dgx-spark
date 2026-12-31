"""Mutation tests for repeated worker timings and answer identity."""

import unittest

import cohort_lines_repeat as run


class Repeat(unittest.TestCase):
    def test_ratios(self):
        def record(t):
            return {
                "process_s": t * 10,
                "generation_s": t * 8,
                "first_s": t * 4,
                "setup": t,
                "later_s": [1.0, 2.0, 3.0, 4.0, 5.0],
                "total": 100,
            }

        rows = [{4: record(2), 8: record(1)}, {4: record(4), 8: record(5)}]
        stats = run.compare(rows)
        self.assertEqual(stats["process_s"]["wins"], 1)
        self.assertEqual(stats["process_s"]["speedup"], 1)
        self.assertEqual(stats["process_s"]["tps_4"], 200 / 60)
        self.assertEqual(stats["later_eligible_s"]["seconds_8"], [11.0, 11.0])
        self.assertEqual(stats["later_fallback_s"]["seconds_4"], [4.0, 4.0])
        with self.assertRaisesRegex(ValueError, "Missing pair"):
            run.compare(rows[:1])
        rows[1][4]["total"] -= 1
        with self.assertRaisesRegex(ValueError, "length"):
            run.compare(rows)

    def test_mismatch(self):
        seen, runs = {}, set()
        answer = {"text": "same", "tokens": 5, "finish": "stop"}
        kernel = {"commit": run.BUILD}
        doc = {
            "profile": "a",
            "build": {"core": {"kernel": kernel}},
            "verified": "a",
            "batches": [{"keys": ["q"], "answers": [answer]}],
        }
        run.align(doc, seen, runs)
        with self.assertRaisesRegex(ValueError, "Reused"):
            run.align(doc, seen, runs)
        doc["verified"] = "b"
        answer["finish"] = "length"
        with self.assertRaisesRegex(ValueError, "Changed answer"):
            run.align(doc, seen, runs)
        doc.update(verified="c", profile="b")
        run.align(doc, seen, runs)
        kernel["commit"] = "other"
        with self.assertRaisesRegex(ValueError, "binary"):
            run.align(doc, seen, runs)


if __name__ == "__main__":
    unittest.main()
