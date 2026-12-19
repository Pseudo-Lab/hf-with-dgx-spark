"""Reject false capture, clock and direct dispatch records."""

import unittest

import draft_capture_check as q


class TestDraft(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(q.ORDER, (False, True, True, False))
        for mode, keys in q.CASES.items():
            for i, compact in enumerate(q.ORDER):
                o = q.options(mode, i)
                self.assertEqual(o["draft"]["compact_graphs"], compact)
                self.assertTrue(o["linked_ple"])
                self.assertEqual(o["draft"]["cycle_width"], 512)
                self.assertEqual(len(q.sequence(mode, i)), 3 * len(keys))

    def test_commits(self):
        for mode in q.CASES:
            for i, direct in enumerate(q.ORDER):
                cfg = q.options(mode, i, commit=True)
                self.assertTrue(cfg["draft"]["compact_graphs"])
                self.assertIs(cfg["linked_commit"], direct)
                self.assertNotIn("linked_commit", q.options(mode, i))
                records = [
                    {
                        "width": w,
                        "back": 0 if direct else w,
                        "words": (90 * (w // 16) + 31 + 114 * (w - 1)) if direct else 0,
                        "capture_ns": 3,
                        "planned": direct,
                    }
                    for w in (32, 32, 64, 64, 128, 256, 512)
                ]
                d = {
                    "linked_captures": records,
                    "setup_ns": 37,
                    "draft_ns": 2,
                    "preflight_ns": 4,
                }
                stats = q.counts(d, direct)
                self.assertEqual(stats["back"], 0 if direct else 1088)
                self.assertEqual(stats["plans"], 7 if direct else 0)
                for key, val in (
                    ("words", 1),
                    ("back", 1),
                    ("planned", not direct),
                    ("capture_ns", 0),
                    ("width", 30),
                ):
                    wrong = [records[0] | {key: val}] + records[1:]
                    with self.assertRaises(ValueError):
                        q.counts(d | {"linked_captures": wrong}, direct)
                with self.assertRaises(ValueError):
                    q.counts(d | {"setup_ns": 26}, direct)

    def test_lengths(self):
        self.assertEqual(len(q.agreement()["lengths"]), 491)
        a = {"history": [[511, 511, i - 1, 510] for i in (2, 16, 17, 32, 211, 512, 18)]}
        self.assertEqual(q.direct(a), [17, 211])
        for i, compact in enumerate(q.ORDER):
            d = {
                "cases": {k: {"trace": a} for k in q.CASES["bf16"]},
                "direct": {k: ([17, 211] if compact else []) for k in q.CASES["bf16"]},
                "reserved_before": 1,
                "reserved_after": 2,
                "ready_reserved": 3,
                "peak": 4,
                "reserved_peak": 5,
                "agreement": None if compact else q.agreement(),
            }
            q.coverage(d, "bf16", i)
            for bad in ({"reserved_peak": 1}, {"direct": {}}, {"agreement": {}}):
                with self.assertRaises(ValueError):
                    q.coverage(d | bad, "bf16", i)

    def test_observed(self):
        d = {
            "graphs": list(range(17)) + [32, 64, 128, 256, 512],
            "draft_ns": 1,
            "setup_ns": 4,
            "reserved_before": 5,
            "reserved_after": 6,
            "ready_allocated": 4,
            "ready_reserved": 6,
            "preflight": [
                {
                    "width": w,
                    "commits": w,
                    "reference_steps": 512 if not i else 0,
                    "forwards": 3,
                    "snapshot_bytes": w * q.ev.V * 2,
                }
                for i, w in enumerate((32, 32, 64, 64, 128, 256, 512))
            ],
            "bytes": 41943040,
            "panel_calls": 7,
            "ahead_calls": 9,
        }
        q.validate_capture(d, "bf16", 1)
        for bad in (
            {"graphs": list(range(513))},
            {"setup_ns": 0},
            {"draft_ns": True},
            {"ready_allocated": 7},
        ):
            with self.assertRaises(ValueError):
                q.validate_capture(d | bad, "bf16", 1)


if __name__ == "__main__":
    unittest.main()
