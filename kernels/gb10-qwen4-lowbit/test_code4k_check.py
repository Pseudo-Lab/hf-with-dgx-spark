"""Negatives for the offline single-stream audit."""

import unittest
from unittest.mock import patch

import code4k_check as c


class TestCode4kRun(unittest.TestCase):
    def setUp(self):
        self.proof = [
            {
                "tokens": i + 3,
                "output": str(i),
                "eos": True,
                "cache": {"index": i},
                "shape": "parsed",
            }
            for i in range(4)
        ]
        self.runs = [
            [
                {
                    "lane": i,
                    "output": str(i),
                    "tokens": i + 3,
                    "cache": c.ev.fingerprint({"index": i}),
                    "first_ns": 1000000000,
                    "last_ns": 3000000000,
                    "total_ns": 4000000000,
                    "events": [],
                }
                for i in seq
            ]
            for seq in c.order(False)
        ]

    def rate(self):
        return c.rates(self.runs, self.proof, c.DIRECT, False)

    def test_pool_intervals(self):
        values = self.rate()
        self.assertEqual(values["decode_tps"], 14 / 8)
        self.assertEqual(values["wall_tps"], 18 / 16)
        self.assertEqual(values["wall_s"], 16)
        self.assertEqual(values["first_s"], 1)
        self.runs[1][0]["last_ns"] = 4000000000
        self.assertEqual(self.rate()["decode_tps"], 14 / 8.5)

    def test_output_drift(self):
        for key, bad in [
            ("lane", True),
            ("lane", 2),
            ("output", "changed"),
            ("tokens", 3),
            ("cache", None),
            ("last_ns", 7000000000),
            ("events", [[1, 1, 1, 0]]),
        ]:
            row = self.runs[1][0]
            old = row[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                row[key] = bad
                self.rate()
            row[key] = old
        self.runs.pop()
        with self.assertRaises(ValueError):
            self.rate()

    def test_no_program_execution(self):
        self.assertEqual(
            c.shape(
                "prefix\n```python\ndef task_func():\n    raise RuntimeError()\n```\n"
            ),
            "task_func",
        )
        self.assertEqual(c.shape("raise RuntimeError()"), "parsed")
        self.assertEqual(c.shape("print("), "unparsed")
        self.assertEqual(c.shape("# def task_func(): pass"), "parsed")

    def test_stop(self):
        for row in self.proof:
            row.update(logits="f" * 64, output="1" * 64)
        with patch.object(c.ev, "cache_size", return_value=17):
            x = c.proof_size(self.proof, {"rows": [{"length": 100}] * 4})
            self.assertEqual(x, {"tokens": 18, "logits": 18 * 248320, "cache": 68})
            self.proof[1]["eos"] = False
            with self.assertRaises(ValueError):
                c.proof_size(self.proof, {"rows": [{"length": 100}] * 4})

    def test_dflash_coverage(self):
        for name in c.DFLASH:
            self.assertEqual(
                c.counts(name, [[7, 7, 2, 0], [3, 3, 3, 0]], 8)["matched"], 5
            )
            for bad in ([[4, 4, 2, 0]], [[7, 7, 0, 0]], [[7, 7, 2, 6]], [[7, 5, 2, 0]]):
                with self.assertRaises(ValueError):
                    c.counts(name, bad, 4)

    def test_draft_identity(self):
        self.assertEqual(c.plan(c.NATIVE), [c.DIRECT])
        self.assertEqual(
            c.policy(c.CHANNEL, c.SERIES)["configuration"]["ko_prefix"], 65536
        )
        self.assertEqual(c.policy(c.LOSSLESS, "draft-rust")["layers"], 20)
        self.assertIsNone(c.policy(c.RING, "draft-bf16")["bits"])
        with self.assertRaises(ValueError):
            c.policy(c.NATIVE, c.SERIES)


if __name__ == "__main__":
    unittest.main()
