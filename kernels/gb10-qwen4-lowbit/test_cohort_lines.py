"""Exercise the JSONL audit using only local reference digests."""

import copy
import unittest

import cohort_lines_check as c


class Lines(unittest.TestCase):
    def test_order(self):
        self.assertEqual(c.keys(0), c.keys(5)[::-1])
        self.assertEqual(c.keys(1), c.keys(3)[::-1])
        self.assertEqual(c.keys(2), c.keys(4)[::-1])
        self.assertEqual(c.keys(1)[-1], "short")
        self.assertEqual(c.keys(2)[0], "mixed")
        self.assertEqual(sum(k not in c.EXTRA for i in range(6) for k in c.keys(i)), 44)

    def test_packed(self):
        for width in (4, 8):
            self.assertIn("--pack-chunks", c.options(c.DENSE, width))
            self.assertEqual(c.options(c.DENSE, width)[2], str(width))
            for i, j in [(0, 5), (1, 3), (2, 4)]:
                self.assertEqual(c.keys(i, width), c.keys(j, width)[::-1])
            self.assertEqual(set(c.keys(0, width)) & c.KOREAN.keys(), set(c.KOREAN))
            self.assertEqual(c.keys(1, width)[-1], "short")
            self.assertEqual(c.keys(2, width), c.keys(2))
            seen = [k for i in range(len(c.PLAN)) for k in c.keys(i, width)]
            self.assertEqual(sum(k in c.KOREAN for k in seen), 16)
            self.assertEqual(sum(k in c.INPUTS and k not in c.EXTRA for k in seen), 28)
        for width in [True, 2, 5, 8.0]:
            with self.assertRaises(ValueError):
                c.options(c.DENSE, width)

    def test_timing(self):
        data = {
            "summary": {
                "target": "bf16",
                "verifications": 90,
                "aggregate_tps": 128,
                "requests": 8,
                "depth": 3,
                "projections": "routes",
                "generation_seconds": 16,
                "batch": 0,
                "join_prefill": 8,
                "join_eligible": True,
                "fixed": False,
                "window_limit": 0,
                "staged_prefill": False,
                "output_tokens": 2048,
                "setup_seconds": 24,
            },
            "wall_ns": 41 * 10**9,
        }
        c.timing(0, data, c.DENSE, 2048)
        for w in (4, 8):
            mixed = copy.deepcopy(data)
            with self.assertRaises(ValueError):
                c.timing(0, mixed, c.DENSE, 2048, w)
            mixed["summary"].update(join_prefill=w, pack_chunks=True)
            c.timing(0, mixed, c.DENSE, 2048, w)
            with self.assertRaises(ValueError):
                c.timing(0, mixed, c.DENSE, 2048, 12 - w)
            with self.assertRaises(ValueError):
                c.timing(0, mixed, c.DENSE, 2048)
        for k, v in [
            ("setup_seconds", 26),
            ("verifications", 0),
            ("batch", True),
            ("aggregate_tps", 128.1),
            ("join_eligible", False),
            ("fixed", True),
            ("generation_seconds", float("nan")),
            ("requests", 4),
        ]:
            bad = copy.deepcopy(data)
            bad["summary"][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                c.timing(0, bad, c.DENSE, 2048)
        data["summary"].update(batch=1, join_eligible=False)
        with self.assertRaisesRegex(ValueError, "Rebuilt"):
            c.timing(1, data, c.DENSE, 2048)
        del data["summary"]["setup_seconds"]
        c.timing(1, data, c.DENSE, 2048)

    def test_outputs(self):
        key = c.keys(0)[0]
        n, h = c.INPUTS[key]
        old = {key: {"output": "1" * 64, "text": "2" * 64}}
        item = old[key] | {
            "prompt_tokens": n,
            "input": h,
            "printed": "3" * 64,
            "tokens": 256,
            "finish": "length",
        }
        c.response(item, key, old)
        for name, value in (
            ("input", "0" * 64),
            ("output", "4" * 64),
            ("text", "5" * 64),
            ("tokens", 255),
            ("finish", "stop"),
        ):
            with self.subTest(k=name), self.assertRaises(ValueError):
                c.response(item | {name: value}, key, old)
        item.update(
            tokens=1, finish="stop", prompt_tokens=27, input=c.INPUTS["short"][1]
        )
        c.response(item, "short", old)
        with self.assertRaises(ValueError):
            c.response(item | {"finish": "length"}, "short", old)


if __name__ == "__main__":
    unittest.main()
