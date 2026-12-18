"""Check compact and per-expert widths and protect against average-only comparisons."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_widths as a


def model():
    return {
        "name": "bit350",
        "format": "exlr8-v4-manifest",
        "num_experts": 256,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "source": "Qwen/Qwen4-35B-A3B @ " + a.BASE,
        "ple": "bf16",
        "layers": {str(i): dict.fromkeys(a.PROJECTIONS, 3 + i % 2) for i in range(40)},
    }


class TestWidths(unittest.TestCase):
    def test_pinned_headers(self):
        data = a.offline()
        left, right = (data[p] for p in (a.SUBMITTED, a.SECOND))
        self.assertEqual(left["nominal_bpw"], 3.5)
        self.assertEqual(left["uniform_layers"], 40)
        self.assertEqual(right["uniform_layers"], 3)
        self.assertEqual(right["same_gate_up"], 5210)
        self.assertEqual(right["same_three"], 3871)
        self.assertEqual(left["code_bytes"] - right["code_bytes"], 1 << 20)
        self.assertEqual(max(t[0] for t in right["bins"]), 4.5)

    def test_positions_matter(self):
        data = model()
        before = a.stats(data, a.SUBMITTED)
        data["layers"]["5"]["down"] = [4] * 256
        after = a.stats(data, a.SECOND)
        self.assertEqual(before["layout"], after["layout"])
        data["layers"]["5"]["down"][:3] = [3, 4.5, 4.5]
        other = a.stats(data, a.SECOND)
        self.assertEqual(before["nominal_bpw"], other["nominal_bpw"])
        self.assertNotEqual(before["layout"], other["layout"])
        self.assertEqual(other["same_three"], 10_237)
        self.assertEqual(other["uniform_layers"], 39)
        with self.assertRaises(ValueError):
            a.stats(data, a.SUBMITTED)
        data["layers"]["5"]["down"].reverse()
        last = a.stats(data, a.SECOND)
        self.assertEqual(last["bins"], other["bins"])
        self.assertNotEqual(last["layout"], other["layout"])

    def test_invalid_width(self):
        for x in (True, 5, 3.5, {}, [3] * 257, [4] * 255, [3] * 255 + [True]):
            with self.subTest(x=str(x)[:20]), self.assertRaises(ValueError):
                data = model()
                data["layers"]["2"]["up"] = x
                a.stats(data, a.SECOND)

    def test_missing(self):
        data = model()
        del data["layers"]["1"]["gate"]
        with self.assertRaises(ValueError):
            a.stats(data, a.SUBMITTED)
        data = model()
        del data["layers"]["39"]
        with self.assertRaises(ValueError):
            a.stats(data, a.SECOND)
        data = model()
        data["source"] = "Qwen/Qwen4-35B-A3B @ " + a.w.CURRENT
        with self.assertRaises(ValueError):
            a.stats(data, a.SUBMITTED)


if __name__ == "__main__":
    unittest.main()
