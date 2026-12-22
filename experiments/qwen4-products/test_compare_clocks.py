"""Regression tests for the recorded GB10 clocks and paired CSV joins."""

import copy
import csv
import tempfile
import unittest
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import compare_clocks as view

ROOT = view.REPORT / "gb10-01"


def ledger(tag, base=None):
    _, file, count = next(v for v in view.SOURCES if v[0] == tag)
    source, _ = view.source((base if base else ROOT) / file, count)
    return list(view.read_group(tag, source))


class Clocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = ledger("replay")
        cls.pairs = ledger("base")

    def test_rounded_display_is_not_time_identity(self):
        original = self.replay[::2]
        replay = self.replay[1::2]
        self.assertEqual(len({r["model"] for r in self.replay}), 72)
        for digits, expected in ((0, 24), (1, 11), (2, 3), (3, 0), (6, 0), (9, 0)):

            def presented(r, digits=digits):
                return (
                    Decimal(r["model"])
                    .scaleb(-9)
                    .quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_EVEN)
                )

            self.assertEqual(
                sum(
                    presented(a) == presented(b)
                    for a, b in zip(original, replay, strict=True)
                ),
                expected,
            )

    def test_two_different_turns(self):
        d = view.verify("replay", self.replay)

        def pair(method):
            return [d["native", "bench", x, 1, method] for x in ("change", "repair")]

        a, b = pair("original")
        x, y = pair("repeated")
        self.assertNotEqual(a["prompt"], b["prompt"])
        self.assertEqual([a["tokens"], b["tokens"]], [2764, 2781])
        self.assertEqual(a["model"] - b["model"], 26072313)
        self.assertEqual(x["model"] - y["model"], -3110324473)
        self.assertEqual(a["model"], a["first"] + a["rest"])

    def test_pairing_survives_order_but_not_corruption(self):
        original = view.verify("base", self.pairs)
        self.assertEqual(original, view.verify("base", self.pairs[::-1]))
        for broken in [self.pairs[1:], self.pairs[:-1] + self.pairs[:1]]:
            with self.assertRaisesRegex(ValueError, "Missing or repeated"):
                view.verify("base", broken)
        for key in ("tokens", "prompt"):
            rows = copy.deepcopy(self.pairs)
            rows[0][key] += 1
            with self.assertRaisesRegex(ValueError, "Paired"):
                view.verify("base", rows)

    def test_raw_totals_precede_display_precision(self):
        self.assertEqual(
            [
                sum(r["model"] for r in self.pairs if r["method"] == name)
                for name in ("native", "krew")
            ],
            [2556849266036, 300304936619],
        )
        self.assertEqual(
            sum(
                x["first"] > y["first"]
                for x, y in zip(self.pairs[::2], self.pairs[1::2], strict=True)
            ),
            11,
        )
        for row in self.pairs:
            self.assertEqual(row["both"], row["model"] + row["browser"])
            self.assertGreater(row["rest"], 0)

    def test_directory_to_response_clock(self):
        data = view.build(ROOT, "base")
        points = data["base"]["records"]
        self.assertEqual(data["base"]["writes"]["file"], "product-file-times.csv")
        self.assertEqual(
            [
                sum(x["saved"] for x in points if x["method"] == k)
                for k in ("native", "krew")
            ],
            [2560316930006, 303528202032],
        )
        d = view.verify("base", points)
        original = [d["bf16", "bench", h, 1, "native"] for h in ("change", "repair")]
        self.assertEqual(original[0]["saved"] - original[1]["saved"], 65345661)
        self.assertEqual(len({v["diskLine"] for v in points}), 24)
        self.assertTrue(all(v["saved"] > v["model"] for v in points))

    def test_file_timestamps_follow_the_right_request(self):
        clocks, _ = view.source(ROOT / "product-file-times.csv", 71)
        pairs, _ = view.source(ROOT / "product-updates/bf16-pairs.csv", 12)
        for key, val in (
            ("model_ns", "1"),
            ("response_sha256", ""),
            ("until_response_ns", "0"),
            ("directory_birth_ns", "33"),
        ):
            with self.subTest(key=key):
                broken = copy.deepcopy(clocks)
                broken[0][key] = val
                with self.assertRaises(ValueError):
                    view.file_clock(copy.deepcopy(self.pairs), pairs, broken)
        with self.assertRaisesRegex(ValueError, "file key"):
            view.file_clock(copy.deepcopy(self.pairs), pairs, clocks[:-1] + [clocks[0]])

    def test_bounds_and_source_drift(self):
        for bad in ("0", "-1", "01", "1e9", "2.1", " 45", str(2**53), ""):
            with self.assertRaises(ValueError):
                view.num(bad)
        view.build(ROOT, "base")
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)
            for key, name, count in view.SOURCES[:2]:
                rows, _ = view.source(ROOT / name, count)
                if key == "replay":
                    row = next(r for r in rows if r["profile"] == "native")
                    row["original_first_ns"] = str(int(row["original_first_ns"]) + 1)
                p = dst / name
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("w", newline="") as stream:
                    w = csv.DictWriter(stream, list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Different original"):
                view.build(dst, "base")

    def test_malformed_clocks(self):
        with self.assertRaisesRegex(ValueError, "First token"):
            view.mode(
                1, "bf16", "bench", "first", 1, "native", "12", "34", "4", first="5"
            )
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            view.mode(
                1,
                "bf16",
                "bench",
                "first",
                1,
                "native",
                "12",
                "34",
                "4",
                outer="4",
                wall="4",
                browser="1",
            )


if __name__ == "__main__":
    unittest.main()
