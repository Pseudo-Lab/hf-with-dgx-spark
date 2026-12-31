"""Test the prefill proof checks with the standard library, no GPU needed."""

import unittest
from copy import deepcopy

import check_hf_prefill as bench


class Checks(unittest.TestCase):
    def test_placement(self):
        self.assertEqual(bench.ORDER, bench.ORDER[::-1])
        for i in range(4):
            self.assertEqual(bench.config(i), bench.config(7 - i))
            self.assertEqual(bench.order(i), bench.order(7 - i)[::-1])
        self.assertEqual(
            bench.config(3)[2], ["--spark-1024", "bf16", "--bf16-prefill", "staged"]
        )

    def test_histogram(self):
        def counts(n):
            return (n.to_bytes(2, "little") * 8 + bytes(496)).hex()

        self.assertEqual(bench.histogram(counts(32768), 32768), [32768] * 8 + [0] * 248)
        for x in (counts(32768)[2:], counts(8192), counts(32768) + "00"):
            self.assertRaises(ValueError, bench.histogram, x, 32768)

    def test_coverage(self):
        events = {
            "routed": 40,
            "residual": 80,
            "exp_staged": 40,
            "w3_inverse": 40,
            "job_transfer": 40,
            "exp_fused_long_up": 40,
            "exp_fused_long_down": 40,
        }
        bench.dispatch(events, 8193, "staged")
        for key, value in events.items():
            self.assertRaises(
                ValueError,
                bench.dispatch,
                {**events, key: value - 1},
                8193,
                "staged",
            )
        self.assertRaises(ValueError, bench.dispatch, events, 8192, "w3")
        for arm in ("fused", "default"):
            base = {"routed": 40, "residual": 80}
            bench.dispatch(base, 8193, arm)
            bench.dispatch(dict(base, job_transfer=40), 8192, arm)
            self.assertRaises(ValueError, bench.dispatch, events, 8193, arm)
            self.assertRaises(ValueError, bench.dispatch, base, 8192, arm)

    def test_clock(self):
        proof = {"output": "h", "cache": {"x": "1"}}
        d = {
            "key": "z",
            "cache": bench.ev.fingerprint(proof["cache"]),
            "output": "h",
            "total_ns": 10,
            "first_ns": 2,
            "last_ns": 9,
        }
        bench.timed(d, "z", proof)
        for k, v in (
            ("output", "x"),
            ("cache", "test"),
            ("key", "zz"),
            ("first_ns", True),
            ("first_ns", 9),
            ("last_ns", 11),
        ):
            self.assertRaises(ValueError, bench.timed, {**d, k: v}, "z", proof)

    def test_precisions(self):
        rows = []
        for i, arm in enumerate(bench.ORDER):
            code = arm == "w3"
            record = {
                "tokens": 2,
                "output": str(code),
                "cache": {},
                "logits": "x",
                "eos": False,
            }
            answers = {k: deepcopy(record) for k in bench.ANSWERS}
            rows.append(
                {
                    "index": i,
                    "arm": arm,
                    "prompt": {"p": code},
                    "answer": answers,
                    "calls": [{"key": k, "ns": i + 1} for k in bench.order(i) * 2],
                    "complete": [
                        {"key": k, "first_ns": 45, "total_ns": 67}
                        for k in bench.ANSWERS
                    ],
                }
            )
        stats = bench.aggregate(rows)
        self.assertEqual(stats["cases"]["cut"]["bf16_from_default"], 1)
        self.assertFalse(stats["equality"]["4096-table"]["output"])
        for change in ("prompt", "answer"):
            changed = deepcopy(rows)
            changed[4][change]["bad"] = "x"
            self.assertRaises(ValueError, bench.aggregate, changed)
        self.assertRaises(ValueError, bench.aggregate, rows[:-1])


if __name__ == "__main__":
    unittest.main()
