"""Make the 128-request audit reject partial coverage or changing clocks."""

import unittest

import lossless128_check as v


class Audit(unittest.TestCase):
    def setUp(self):
        self.fixed = [{"prompt": 130, "output_sha256": str(i)} for i in range(128)]
        self.row = {
            "step": 0,
            "setup_ns": 10,
            "proof": v.ev.fingerprint(self.fixed),
            "head": "d32",
            "period": 8,
            "vocab_grid": [["vocab12_d32", 80, 97, 256]] * 4,
            "delta_grid": {"batch_delta16_l8": 480},
            "pending": 4 + 7 * 128 * 30 * 32 * 260 * 4,
            "experts": ["capture_tiled_up", "capture_tiled_down"] * 40,
            "panels": (["panel_joint"] * 12 + ["panel_query"] * 4) * 10,
            "mixers": ["mixer_down128", "mixer_up64"] * 81,
            "allocated": 1,
            "reserved": 2,
            "screened": 0,
            "plans": 16 * 40,
            "timed": {
                "requests": list(range(128)),
                "count": 64,
                "ttft_ms": 20.0,
                "decode_ms": 80.0,
                "total_ms": 101.0,
                "output_sha256": [str(i) for i in range(128)],
            },
        }

    def test_capture(self):
        v.audit_graph(self.row, "d32", 8)
        for k, bad in [
            ("head", "d16"),
            ("period", 4),
            ("vocab_grid", v.grid("d16")),
            ("delta_grid", {"batch_delta16": 480}),
            ("experts", []),
            ("pending", 4),
            ("mixers", []),
            ("panels", []),
        ]:
            with self.assertRaises(ValueError):
                v.audit_graph({**self.row, k: bad}, "d32", 8)

    def test_proof(self):
        v.trial(self.row, "d32", 8, 0, self.fixed)
        for k, bad in [
            ("setup_ns", 0),
            ("proof", "x"),
            ("plans", 0),
            ("screened", 1),
            ("allocated", 3),
            ("timed", dict(self.row["timed"], total_ms=90)),
            ("timed", dict(self.row["timed"], output_sha256=["x"] * 128)),
        ]:
            with self.assertRaises(ValueError):
                v.trial({**self.row, k: bad}, "d32", 8, 0, self.fixed)
        with self.assertRaises(ValueError):
            v.trial(dict(self.row, step=4), "d32", 8, 4, self.fixed)

    def test_ratios(self):
        for mode in ("screen", "full"):
            seq = v.order(mode)
            self.assertEqual(seq, seq[::-1])
            rows = [
                dict(self.row, timed=dict(self.row["timed"], total_ms=t))
                for t in (200, 180, 160, 140, 150, 160)
            ]
            scores = v.summarize(mode, rows)
            self.assertEqual(scores["tokens_per_pass"], 8192)
            self.assertEqual(scores["full_logits"], 6 * 8192 * 248320)
            ratios = list(scores["ratios"].values())
            self.assertEqual(ratios[1]["total"], 1.2)
            self.assertEqual(ratios[1]["pairs"], [200 / 160, 160 / 140])


if __name__ == "__main__":
    unittest.main()
