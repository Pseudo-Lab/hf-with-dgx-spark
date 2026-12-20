"""Reject wrong precision, skipped experts, and mismatched clock or payload evidence."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import lane_model_check as v


def example(bits):
    d = {
        "matrices": [],
        "bits": bits,
        "sample": v.fit.WORDS[str(bits)],
        "prepare_ns": 241,
    }
    for i in range(80):
        name = list(v.SHAPES)[i % 2]
        m, k = v.SHAPES[name]
        words = 256 * m * k
        row = {
            "layer": i // 2,
            "side": name,
            "input": f"{i + 240:064x}",
            "canonical": f"{i:064x}",
            "encode_ns": 1,
            "stores": {
                tag: {
                    "bytes": words * v.width(tag) // 16,
                    "ns": 1,
                    "values": words,
                    "sha256": f"{i + j * 80:064x}",
                }
                for j, tag in enumerate(v.modes(bits), 1)
            },
        }
        d["matrices"].append(row)
    return d


class LaneModel(unittest.TestCase):
    def test_precision(self):
        for b in (False, 0, 1, 2.0, 4, "3"):
            self.assertRaises(ValueError, v.modes, b)
        self.assertRaises(ValueError, v.width, "bad2")
        for b in (2, 3):
            wide, packed = v.modes(b)
            self.assertEqual(v.order(b), [wide, packed, packed, wide])
            self.assertEqual(v.size(wide), 28378242296)
            self.assertEqual(v.size(wide) - v.size(packed), 2013265920 * (7 - 2 * b))
            self.assertEqual(v.calls(wide), ["lane40_up", "lane40_down"] * 40)
            self.assertEqual(v.calls(packed), [f"lane{b}5_up", f"lane{b}5_down"] * 40)

    def test_seven_bit_tags(self):
        for b in (2, 3):
            d = example(b)
            packed = f"packed{b}"
            expected = deepcopy(d["matrices"])
            args = {"sign128": True, "expected_sample": "f" * 64}
            d["sample"] = args["expected_sample"]
            self.assertRaises(ValueError, v.matrices, d, expected, **args)
            for row in d["matrices"]:
                target = row["stores"][packed]
                target["bytes"] = target["values"] * (8 * b + 7) // 64
            self.assertEqual(
                v.matrices(d, expected, **args)["checked_values"], 32212254720
            )
            self.assertRaises(
                ValueError, v.matrices, d, expected, expected_sample=d["sample"]
            )
            d["matrices"][-1]["stores"][packed]["bytes"] -= 1
            self.assertRaises(ValueError, v.matrices, d, expected, **args)

    def test_storage(self):
        for b in (2, 3):
            d = example(b)
            expected = deepcopy(d["matrices"])
            self.assertEqual(v.matrices(d, expected)["checked_values"], 32212254720)
            self.assertRaises(ValueError, v.matrices, d, expected, compact_only=True)
            for field, value in (
                ("encode_ns", False),
                ("input", "3" * 64),
                ("canonical", "7" * 32),
                ("canonical", d["matrices"][0]["canonical"]),
                ("side", "wrong"),
                ("layer", 0),
            ):
                bad = deepcopy(d)
                bad["matrices"][-1][field] = value
                self.assertRaises(ValueError, v.matrices, bad, expected)
            for field, value in (
                ("bytes", 0),
                ("values", 123),
                ("ns", 0),
                ("sha256", "4"),
            ):
                bad = deepcopy(d)
                bad["matrices"][0]["stores"][f"packed{b}"][field] = value
                self.assertRaises(ValueError, v.matrices, bad, expected)
            for field, value in (
                ("prepare_ns", 240),
                ("sample", v.fit.WORDS[str(5 - b)]),
                ("matrices", expected[:-1]),
            ):
                self.assertRaises(ValueError, v.matrices, {**d, field: value}, expected)
            for row in d["matrices"]:
                del row["stores"][f"wide{b}"]
            self.assertRaises(ValueError, v.matrices, d, expected)
            self.assertEqual(
                v.matrices(d, expected, compact_only=True)["checked_values"],
                v.budgets.EXPERTS,
            )

    def test_pairs(self):
        d = {
            "order": v.order(2),
            "passes": [
                {
                    "mode": k,
                    "target_bytes": v.size(k),
                    "calls": v.calls(k),
                    "inputs": {k: r[1] for k, r in v.ev.CASES.items()},
                    "traces": {key: {} for key in v.ev.CASES},
                    "runs": [],
                }
                for k in v.order(2)
            ],
        }
        for x in d["passes"][:2]:
            x["answers"] = []
        with (
            patch.object(v, "checks"),
            patch.object(v.ev, "trace"),
            patch.object(v.base, "timing"),
        ):
            for i, k, r in (
                (0, "mode", "wide3"),
                (0, "target_bytes", 1),
                (0, "calls", v.calls("packed2")),
                (0, "inputs", {}),
                (1, "answers", [{}]),
                (3, "answers", []),
                (3, "traces", {key: {"logits": 1} for key in v.ev.CASES}),
            ):
                bad = deepcopy(d)
                bad["passes"][i][k] = r
                self.assertRaises(ValueError, v.audit, bad, None, False, 2)


if __name__ == "__main__":
    unittest.main()
