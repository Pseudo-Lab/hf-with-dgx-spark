"""Reject incomplete, mismatched or incommensurate context trials on CPU."""

import unittest
from copy import deepcopy

import context_check as ctx


class ContextEvidence(unittest.TestCase):
    def setUp(self):
        self.folder = ctx.peer.OUT
        self.data = ctx.ev.read(self.folder / ctx.name("short", ctx.DENSE))
        self.reference = ctx.ev.read(self.folder / ctx.name("short", ctx.REFERENCE))[
            "proof"
        ]
        self.row = self.data["runs"][0][0]

    def test_single_and_batch(self):
        for rows in [self.data["proof"], *self.data["four"]["proof"]]:
            result = ctx.proofs(rows, "short", self.reference)
            self.assertEqual(
                result, {"tokens": 512, "logits": 127139840, "cache": 105115520}
            )

    def test_changed_id_logits_or_eos(self):
        for key in ("logits", "output", "eos"):
            rows = deepcopy(self.data["proof"])
            rows[0][key] = True if key == "eos" else "0" * 64
            with self.subTest(key), self.assertRaisesRegex(ValueError, "Changed IDs"):
                ctx.proofs(rows, "short", self.reference)

    def test_changed_batch_cache(self):
        for k in self.reference[0]["cache"]:
            rows = deepcopy(self.data["four"]["proof"][2])
            rows[1]["cache"][k]["sha256"] = "f" * 64
            with self.subTest(k), self.assertRaisesRegex(ValueError, "Changed IDs"):
                ctx.proofs(rows, "short", self.reference)

    def test_incomplete_or_reordered(self):
        runs = self.data["runs"]
        for r in (
            runs[:-1],
            [runs[1], runs[0], runs[2]],
            [runs[0], runs[1], runs[2][:-1]],
        ):
            with self.assertRaises(ValueError):
                ctx.aggregate(r, self.reference, "short", ctx.DENSE, "series")

    def test_timed_generations(self):
        n = self.row["first_ns"]
        for key, value in (
            ("cache", "0" * 64),
            ("output", "0" * 64),
            ("first_ns", False),
            ("last_ns", n),
            ("total_ns", n),
            ("width", 4),
            ("index", True),
            ("tokens", 127),
            ("series_blocks", True),
        ):
            with self.subTest(key), self.assertRaises(ValueError):
                ctx.sample(self.row | {key: value}, self.reference[0], 0, "series")

    def test_early_eos_is_not_a_speedup(self):
        data = ctx.ev.read(self.folder / "short-comparison.json")
        comparison = ctx.contrasts(
            data["measurements"], ctx.ev.read(self.folder / "tensorfold.json")
        )
        early = [r for r in comparison if not r["complete_length"]]
        self.assertEqual(
            [(r["profile"], r["index"], r["tokens"], r["width"]) for r in early],
            [(ctx.PACKED, 3, 11, 1), (ctx.PACKED, 3, 11, 4)],
        )
        for r in early:
            self.assertIsNone(r["wall_ratio"])
            self.assertIsNone(r["per_request_decode_ratio"])


if __name__ == "__main__":
    unittest.main()
