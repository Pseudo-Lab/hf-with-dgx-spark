"""Exercise the CLI result checker on synthetic rows without model imports."""

import io
import json
import unittest
from contextlib import redirect_stdout

import queue32_example as ex


def mock_run(tuned):
    group = []
    for j in range(ex.N):
        started = int(j >= 32)
        row = {
            "generated_ids": [43, 248044],
            "slot": j % 32,
            "request_index": j,
            "first_step": started,
            "last_step": started + 1,
            "batch_size": 32,
            "batch_tokens": 2 * ex.N,
            "thinking": False,
            "prompt_tokens": 31,
            "text": str(j + 29),
            "prefill_group": 8,
            "expert_tile": 32,
            "attn_tile": 32,
            "engine": "stream",
            "draft": None,
            "profile": "user-cache",
            "screen_head": False,
            "rust_delta": True,
            "rust_gate_kv": True,
            "rust_w3": True,
            "skip_idle_experts": True,
            "rust_mixer": True,
            "refill": True,
        }
        if tuned:
            row.update(w3_queue32="both", batch_state="p4w16")
        group.append(row)
    return group


class TestCLI(unittest.TestCase):
    def test_valid(self):
        out = io.StringIO()
        with redirect_stdout(out):
            ex.verify(mock_run(False), mock_run(True))
        report = json.loads(out.getvalue())
        self.assertEqual(report["requests"], ex.N)
        self.assertEqual(report["ended"], ex.N)
        self.assertEqual(report["tokens"], 2 * ex.N)
        self.assertEqual(len(report["output_sha256"]), 64)

    def test_uneven_lengths(self):
        first = mock_run(False)
        first[6]["generated_ids"] = [248046]
        first[6]["last_step"] = 0
        for j, slot in enumerate((6, 0, 1, 2)):
            first[32 + j].update(
                slot=slot, first_step=int(j > 0), last_step=int(j > 0) + 1
            )
        for row in first:
            row["batch_tokens"] -= 1
        ex.audit(first, False)

    def test_corrupt(self):
        for field, value in [
            ("batch_state", "triton"),
            ("rust_delta", False),
            ("w3_queue32", "base"),
            ("generated_ids", [44, 248044]),
            ("generated_ids", [43, 248046]),
            ("generated_ids", [248044, 248044]),
            ("generated_ids", [43, 42]),
            ("slot", 4),
            ("first_step", 0),
            ("request_index", 35),
            ("thinking", True),
            ("batch_tokens", 70),
            ("prompt_tokens", 29),
            ("text", "other"),
        ]:
            with self.subTest(field=field, value=value):
                rows = mock_run(True)
                rows[32][field] = value
                with self.assertRaises(ValueError):
                    ex.verify(mock_run(False), rows)
        with self.assertRaises(ValueError):
            ex.audit(mock_run(False)[:-1], False)


if __name__ == "__main__":
    unittest.main()
