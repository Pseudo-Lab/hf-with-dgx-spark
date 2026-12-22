"""Regression tests for paired inputs, bounded replays, and delivered files."""

import copy
import csv
import io
import unittest

import audit_handoff as a
import tasks


def matched():
    cases = {
        c: {
            "input": c,
            "prompt": 1,
            "output": c,
            "response": c,
            "eos": True,
            "tokens": 2,
            "quality": {"missed": []},
        }
        for c in tasks.CASES
    }
    products = {k: {"cases": copy.deepcopy(cases)} for k in a.h.ARMS}
    proof = {
        k: [{"cache": c, "logits": c, "output": c} for c in tasks.CASES]
        for k in a.h.ARMS + a.h.SCALARS
        if k not in a.h.PEERS
    }
    return products, proof


class Compare(unittest.TestCase):
    def test_different_weights_can_write_different_html(self):
        data, p = matched()
        data["channel4"]["cases"]["bench"]["response"] = "new"
        a.compare(data, p)
        data["native"]["cases"]["bench"]["response"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "Different BF16"):
            a.compare(data, p)

    def test_pair_input(self):
        for path in a.h.ARMS:
            with self.subTest(path=path):
                data, p = matched()
                data[path]["cases"]["stock"]["input"] = "changed"
                with self.assertRaisesRegex(
                    ValueError, "Different maintenance request"
                ):
                    a.compare(data, p)

    def test_reference_is_bound(self):
        for arm in ("native", "w3-scalar", "channel4-scalar"):
            for k in ("logits", "cache", "output"):
                data, p = matched()
                p[arm][-1][k] = "other"
                with self.assertRaisesRegex(ValueError, "logits"):
                    a.compare(data, p)

    def test_clock_bounds(self):
        d = {"timing": {"first_ns": 5, "last_ns": 12, "total_ns": 17}, "outer_ns": 18}
        self.assertEqual(a.duration(d, "w3"), 17)
        d["outer_ns"] = 16
        with self.assertRaisesRegex(ValueError, "Clock"):
            a.duration(d, "bf16")

    def test_nanosecond_csv(self):
        keys = (
            "case",
            "turn",
            "prompt",
            "tokens",
            "original_first_ns",
            "repeated_first_ns",
            "repeated_outer_ns",
            "input",
            "output",
            "response",
            "cache",
            "logits",
        )
        test = {k: 1 for k in keys}
        test.update(
            original_ns=2_000_000_001,
            repeated_ns=1_999_999_999,
            repeated_outer_ns=2_000_100_000,
        )
        arms = {
            k: {"replay": {"timings": [test]}}
            for k in ("native", "bf16", "w3", "channel4")
        }
        csv_text = a.replay_csv({"arms": arms}).decode()
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["original_seconds"], "2.000000001")
        self.assertEqual(rows[0]["repeated_seconds"], "1.999999999")
        self.assertEqual(rows[0]["difference_ns"], "-2")

    def test_history_is_mandatory(self):
        base = {"attempts": [{"case": "stock", "turn": 1}]}
        with self.assertRaisesRegex(ValueError, "Missing request"):
            a.repeat(None, "bf16", base, [])
        with self.assertRaisesRegex(ValueError, "Unexpected replay"):
            a.repeat(None, "sparkles", base, [{}])

    def test_display_digits_do_not_create_equal_timers(self):
        from decimal import Decimal
        from unittest.mock import patch

        import precision

        measurements = [
            ["원본 기능 추가", 2764, "213.393170961", True],
            ["원본 오류 수정", 2781, "213.367098648", True],
        ]
        with patch.object(precision.measured, "source_rows", return_value=measurements):
            groups = precision.variants(None)
        self.assertEqual(list(groups), [0, 1, 2, 3, 9])
        self.assertEqual(groups[9], measurements)
        self.assertEqual([a[2] for a in groups[2]], ["213.39", "213.37"])
        for places, group in groups.items():
            self.assertEqual(group[0][2] == group[1][2], places < 2)
            for index, (_, _, text, _) in enumerate(group):
                self.assertEqual(
                    Decimal(text), round(Decimal(measurements[index][2]), places)
                )

    def test_precision_checks_rows_time_and_rate_independently(self):
        import precision

        rows = [
            ["원본 기능 추가", 2764, "213.393170961", True],
            ["원본 오류 수정", 2781, "213.367098648", True],
        ]
        view = {
            "count": 2,
            "rows": [
                "원본 기능 추가 2,764 213.393170961 12.95",
                "원본 오류 수정 2781 213.367098648 13.03",
            ],
        }
        self.assertTrue(all(precision.verify_view(view, rows).values()))
        view["rows"][0] = "원본 기능 추가 2764 213.39 12.95"
        self.assertEqual(
            precision.verify_view(view, rows),
            {"two_rows": True, "both_rates": True, "both_times": False},
        )
        view["rows"][0] = "원본 기능 추가 2764 213.393170961 13.03"
        self.assertEqual(
            precision.verify_view(view, rows),
            {"two_rows": True, "both_rates": False, "both_times": True},
        )
        view["rows"][0] = view["rows"][1]
        self.assertFalse(any(precision.verify_view(view, rows).values()))


if __name__ == "__main__":
    unittest.main()
