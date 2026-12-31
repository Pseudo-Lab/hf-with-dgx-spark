"""Negative controls for the three-way full vocabulary comparison."""

import unittest
from pathlib import Path

import check_ptx
import row_exchange_check as c


class Check(unittest.TestCase):
    def test_labels(self):
        d = {
            "predecessor": c.PREVIOUS,
            "ptx": [c.BEFORE, c.AFTER],
            "arms": {
                name: {"previous_functions": sorted(keys)}
                for name, keys in c.REPLACED.items()
            },
        }
        c.identities(d, False)
        d["arms"]["body"]["previous_functions"] = []
        with self.assertRaises(ValueError):
            c.identities(d, False)

    def test_order(self):
        data = [
            {
                "layout": tag,
                "ns": t,
                "events": [{"first_ns": 2, "last_ns": t - 2} for _ in range(32)],
            }
            for tag, t in zip(c.TRIALS, (100, 80, 64, 64, 80, 100), strict=True)
        ]
        s = c.summary(data)
        self.assertEqual(s["leader-body"]["speedup"], 1.25)
        self.assertEqual(s["leader-all"]["pairs"], [100 / 64, 100 / 64])
        self.assertAlmostEqual(s["body-all"]["decode_speedup"], 76 / 60)
        with self.assertRaises(ValueError):
            c.summary(data[:-1])

    def test_integer_xor(self):
        source = Path(c.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
        text = source.read_text()
        check_ptx.screen_ptx(text)
        key = ".visible .entry vocab4_d32("
        head, body = text.split(key, 1)
        for old, new in (
            ("recv,send,2,31", "recv,send,4,31"),
            ("@write st.global.b16", "st.global.b16"),
        ):
            with self.assertRaises(ValueError):
                check_ptx.screen_ptx(head + key + body.replace(old, new, 1))


if __name__ == "__main__":
    unittest.main()
