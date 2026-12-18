"""Reject an incomplete or reordered comparison of nested expert models."""

import unittest
from copy import deepcopy

import nested_check as study


class Nested(unittest.TestCase):
    def test_arms(self):
        self.assertEqual(len(set(study.INDICES)), 38)
        self.assertEqual(
            [i for i in study.ORDER if i.endswith("2")], ["wide2", "p2", "p2", "wide2"]
        )
        self.assertEqual(
            [i for i in study.ORDER if i.endswith("3")], ["p3", "wide3", "wide3", "p3"]
        )
        self.assertEqual(study.size("wide2"), study.size("p4"))
        self.assertEqual(study.size("p4") - study.size("p3"), 4_026_531_840)
        self.assertEqual(study.size("p3") - study.size("p2"), 4_026_531_840 + 80 * 192)
        self.assertEqual(study.calls("wide3"), ["p4_up", "p4_down"] * 40)
        self.assertEqual(study.calls("p2"), ["prefix2_up", "prefix2_down"] * 40)

    def test_reject_incomplete_model(self):
        out = {"matrices": [], "prepare_ns": 300}
        pilot = {"panels": {}}
        for i in range(40):
            for k in study.prefix.SHAPES:
                n = len(out["matrices"])
                row = {
                    "layer": i,
                    "side": k,
                    "input": f"{n:064x}",
                    "packed": f"{n + 80:064x}",
                    "encode_ns": 1,
                    "tile_ns": 2,
                }
                if i == 20:
                    row["panel"] = {"input": row["input"], "packed": row["packed"]}
                    pilot["panels"][k] = row["panel"].copy()
                out["matrices"].append(row)
        self.assertEqual(study.matrices(out, pilot)["tile_s"], 160 / 1e9)
        with self.assertRaises(ValueError):
            study.matrices({"matrices": out["matrices"][:-2]}, pilot)
        for i, k, v in (
            (0, "encode_ns", True),
            (79, "layer", 38),
            (40, "panel", {"input": "a" * 64}),
            (38, "input", "0" * 64),
        ):
            wrong = deepcopy(out)
            wrong["matrices"][i][k] = v
            with self.assertRaises(ValueError):
                study.matrices(wrong, pilot)

    def test_time(self):
        fp = study.ev.fingerprint
        traces = {
            k: {"output": [n], "cache": [n + 1]}
            for n, k in enumerate(("short", "code"))
        }
        row = {
            k: {
                "ns": 100,
                "first_ns": 20,
                "decode_ns": 79,
                "output": fp(x["output"]),
                "state": fp(x["cache"]),
            }
            for k, x in traces.items()
        }
        args = [row, dict(reversed(row.items()))]
        study.timing(args, traces)
        with self.assertRaises(ValueError):
            study.timing([row, row], traces)
        for k, v in (
            ("ns", 98),
            ("first_ns", -1),
            ("decode_ns", 1.0),
            ("state", "b" * 64),
            ("output", ""),
        ):
            broken = deepcopy(args)
            broken[1]["short"][k] = v
            with self.assertRaises(ValueError):
                study.timing(broken, traces)


if __name__ == "__main__":
    unittest.main()
