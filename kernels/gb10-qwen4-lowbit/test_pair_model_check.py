"""Reject swapped books, truncated comparisons, and inactive expert paths."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import pair_model_check as check
import test_lane_model_check as mock


def runs(bits):
    rows = []
    for i, tag in enumerate(check.lane.order(bits)):
        d = {
            "mode": tag,
            "bytes": check.size(tag),
            "decode": check.prompt.stamp(check.calls(tag, grouped=False)),
            "prefill": {
                k: check.prompt.stamp(check.calls(tag, grouped=True))
                for k in check.ev.CASES
            },
            "inputs": {k: v[1] for k, v in check.ev.CASES.items()},
            "traces": dict.fromkeys(check.ev.CASES, 1),
            "runs": [1, 2] * check.prompt.REPS,
        }
        if i < 2:
            d.update(
                answers=[{"index": j, "cache": 3} for j in range(450)], validation_ns=3
            )
        rows.append(d)
    return {"passes": rows}


class PairModel(unittest.TestCase):
    def test_sample(self):
        for bits in (2, 3):
            d = mock.example(bits)
            sample = "6" * 64
            fn = check.lane.matrices
            self.assertRaises(ValueError, fn, d, d["matrices"], expected_sample=sample)
            d["sample"] = sample
            out = fn(d, d["matrices"], expected_sample=sample)
            self.assertEqual(out["checked_values"], 32212254720)
            self.assertRaises(ValueError, fn, d, d["matrices"])

    def test_storage(self):
        self.assertEqual(check.size("wide2"), check.size("wide3"))
        for tag, extra in (
            ("packed2", 1024),
            ("packed3", 4096),
            ("wide2", 4096),
            ("wide3", 4096),
        ):
            self.assertEqual(check.size(tag) - check.lane.size(tag), 80 * (extra - 256))
            self.assertEqual(len(check.calls(tag, grouped=True)), 120)
            self.assertEqual(len(check.calls(tag, grouped=False)), 80)
        self.assertRaises(ValueError, check.size, "packed4")

    def test_table_family(self):
        self.assertRaises(ValueError, check.extra, "unknown")
        for b in (2, 3):
            tagged = {"sets": {f"same{b}": 123, f"walsh{b}": 456}}
            self.assertEqual(check.item(tagged, b, "same"), 123)
            self.assertEqual(check.item(tagged, b, "walsh"), 456)
            cross = {
                "sets": {
                    str(b): {
                        "trials": {"none": {"levels": [1]}, "quarter": {"levels": [2]}},
                        "winner": "quarter",
                        "last": {"words": "fourth"},
                        "third": {"words": "third"},
                    }
                }
            }
            self.assertEqual(
                check.item(cross, b, "cross128"), {"levels": [2], "words": "fourth"}
            )
            for family in ("walsh", "same", "sign128", "walsh128", "cross128"):
                d = runs(b)
                d["scheme"] = family
                for x in d["passes"]:
                    tag = x["mode"]
                    x["bytes"] = check.lane.size(tag)
                    prefix = (
                        ("lane" if family == "same" else "walsh")
                        + str(5 * check.lane.width(tag))
                        + "_"
                    )
                    if family in ("sign128", "walsh128", "cross128"):
                        compact = tag.startswith("packed")
                        x["bytes"] += 80 * (2048 - 256) + (1509949440 if compact else 0)
                        prefix = "sign128_" + str(8 * b + 7 if compact else 32) + "_"
                        self.assertEqual(check.size(tag, scheme=family), x["bytes"])
                    dec = prefix + (
                        "token_"
                        if family == "cross128" and tag.startswith("packed")
                        else ""
                    )
                    up = prefix if b == 3 else dec
                    x["decode"] = check.prompt.stamp([up + "up", dec + "down"] * 40)
                    x["prefill"] = dict.fromkeys(
                        check.ev.CASES,
                        check.prompt.stamp(
                            ["lane_jobs", prefix + "batch_up", prefix + "batch_down"]
                            * 40
                        ),
                    )
                with (
                    patch.object(check.ev, "trace"),
                    patch.object(check.lane.base, "timing"),
                ):
                    self.assertEqual(len(check.examine(d, b, scheme=family)), 450)
                    self.assertRaises(ValueError, check.examine, d, b)
                    for key, bad in [
                        ("bytes", check.size("wide2")),
                        ("decode", [80, "00"]),
                        ("prefill", {}),
                    ]:
                        copy = deepcopy(d)
                        copy["passes"][1][key] = bad
                        self.assertRaises(
                            ValueError, check.examine, copy, b, scheme=family
                        )
                    d["scheme"] = "same" if family == "walsh" else "walsh"
                    self.assertRaises(ValueError, check.examine, d, b, scheme=family)

    def test_single_route(self):
        with (
            patch.object(check.lane.base, "timing"),
            patch.object(check.prompt, "summary", return_value=42),
        ):
            for b in (2, 3):
                d = runs(b)
                d["scheme"] = "cross128"
                tag = f"packed{b}"
                self.assertRaises(ValueError, check.single_route, d, b)
                rows = []
                order = check.route_order(b)
                self.assertEqual(order, order[::-1])
                self.assertEqual(len(order), 4 if b == 2 else 6)
                for variant in order:
                    p = deepcopy(d["passes"][2])
                    prefix = f"sign128_{b * 8 + 7}_" + (
                        "token_" if variant == "single" else ""
                    )
                    p.update(
                        bytes=check.size(tag, scheme="cross128"),
                        mode=variant,
                        decode=check.prompt.stamp(
                            [
                                prefix + "up",
                                prefix
                                + ("token_down" if variant == "down" else "down"),
                            ]
                            * 40
                        ),
                    )
                    rows.append(p)
                d["single_route"] = rows
                wanted = {"single_route": 42}
                if b == 3:
                    wanted.update(down_only=42, down_vs_both=42)
                    wrong_up = deepcopy(d)
                    wrong_up["single_route"][2]["decode"] = rows[1]["decode"]
                    self.assertRaises(ValueError, check.single_route, wrong_up, b)
                self.assertEqual(check.single_route(d, b), wanted)
                for field, wrong in [
                    ("decode", rows[0]["decode"]),
                    ("bytes", 0),
                    ("mode", "canonical"),
                    ("traces", {}),
                    ("prefill", {}),
                    ("inputs", {}),
                    ("answers", []),
                    ("runs", []),
                ]:
                    changed = deepcopy(d)
                    changed["single_route"][1][field] = wrong
                    self.assertRaises(ValueError, check.single_route, changed, b)
                d["scheme"] = "walsh128"
                self.assertRaises(ValueError, check.single_route, d, b)

    def test_passes(self):
        with patch.object(check.ev, "trace"), patch.object(check.lane.base, "timing"):
            for bits in (2, 3):
                orig = runs(bits)
                self.assertEqual(len(check.examine(orig, bits)), 450)
                for key, bad in (
                    ("decode", []),
                    ("prefill", {}),
                    ("answers", []),
                    ("bytes", 1),
                    ("traces", {}),
                    ("mode", "scalar"),
                    ("validation_ns", 0),
                    ("runs", []),
                    ("inputs", {}),
                ):
                    d = deepcopy(orig)
                    d["passes"][1][key] = bad
                    self.assertRaises(ValueError, check.examine, d, bits)
                orig["passes"][1]["answers"][-1]["cache"] = 42
                self.assertRaises(ValueError, check.examine, orig, bits)


if __name__ == "__main__":
    unittest.main()
