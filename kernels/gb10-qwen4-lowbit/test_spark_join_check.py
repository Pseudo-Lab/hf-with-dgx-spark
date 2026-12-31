"""Reject a changed prefill count or a QSA choice based on one timing order."""

import unittest
from unittest.mock import patch

import spark_http_check as study
import summarize


class LegacyRecording(unittest.TestCase):
    def test_named_helper_only(self):
        path = summarize.ev.HERE / "record.py"
        raw = path.read_bytes()
        self.assertEqual(summarize.digest(raw), summarize.NAMED_RECORD)
        before = raw[: raw.index(b"def named_environment(")].replace(
            b"import triton\n\nfrom accuracy", b"import triton\nfrom accuracy", 1
        )
        old = before + raw[raw.index(b"def hardware(") :]
        self.assertEqual(summarize.digest(old), summarize.STRIPED_RECORD)
        matches = summarize.harness_matches
        self.assertTrue(matches(path, summarize.FIRST_RECORD))
        self.assertFalse(matches(path, summarize.STRIPED_RECORD))
        with patch.object(type(path), "read_bytes", return_value=old):
            self.assertTrue(matches(path, summarize.FIRST_RECORD))
        with patch.object(type(path), "read_bytes", return_value=raw + b"\n"):
            self.assertFalse(matches(path, summarize.FIRST_RECORD))


class Joined(unittest.TestCase):
    def test_shared(self):
        correct = {
            "prompt_plan": 160,
            "job_transfer": 160,
            "shared_prompt_head": 4,
            "prompt_projection": 160,
            "prompt_qkv_z": 120,
            "prompt_cut": 120,
            "group_prefill_replay": 0,
        }
        study.verify_prompts(correct)
        for name, count in correct.items():
            for value in (float(count), count + 1):
                with self.assertRaises(ValueError):
                    study.verify_prompts(correct | {name: value})
        with self.assertRaises(ValueError):
            study.verify_prompts({})

    def test_chunks(self):
        joined = study.prompts()
        rows = joined | {"prompt_chunk": 120}
        study.verify_prompts(rows, True)
        for wrong in (
            joined,
            rows | {"prompt_chunk": True},
            rows | {"prompt_chunk": 120.0},
            rows | {"prompt_chunk": 119},
        ):
            with self.assertRaises(ValueError):
                study.verify_prompts(wrong, True)
        with self.assertRaises(ValueError):
            study.verify_prompts(rows)

    def test_arrivals(self):
        from spark_join_check import arrivals

        clients = [
            {"chunks": [(i + 1) * 10**6, (i + 1) * 10**6 + 10**9 + (i > 31)]}
            for i in range(64)
        ]
        result = arrivals({"runs": [{"kind": "http", "clients": clients}] * 2})
        self.assertEqual(result["first"], {"median_ms": 32.5, "p95_ms": 61.0})
        self.assertEqual(
            [r["median_ms"] for r in result["groups"]], [20.5, 28.5, 36.5, 44.5]
        )
        self.assertEqual(result["over_second"], 64)
        self.assertEqual(result["gap"]["median_ms"], 1000.0000005)

    def test_policy(self):
        for p, q, idx in [
            (1.02, 1.01, 1),
            (1.1, 0.99, 0),
            (1, 1.05, 0),
            (0.95, 0.99, 0),
        ]:
            self.assertEqual(study.choose_qsa({"pairs": [p, q]}), study.JOINED[idx])
        for bad in ([], [1.2], [True, 1.1], [1.1, float("inf")], [0.3, 1.2, 1.7]):
            with self.assertRaises(ValueError):
                study.choose_qsa({"pairs": bad})


if __name__ == "__main__":
    unittest.main()
