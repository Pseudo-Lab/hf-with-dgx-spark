"""Negative controls for the saved CLI evidence. No model or network required."""

import copy
import unittest

import audit_launch as audit

plan = audit.plan


class ClockTests(unittest.TestCase):
    def test_digest_and_three_lines(self):
        # JSON string with a Unicode line separator is one delivery.
        line = '{"text": "a\u2028b"}\n'.encode()
        body = line * 3
        digest = plan.tasks.digest(body)
        self.assertEqual(len(audit.parsed(body, digest)), 3)
        for broken in [
            line * 2,
            line * 4,
            body[:-1],
            body + b" ",
            body.replace(b"b", b"a"),
        ]:
            with self.assertRaises(ValueError):
                audit.parsed(broken, digest)
        for broken in [line * 2, line * 4, body[:-1], b"NaN\n" * 3]:
            with self.assertRaises(ValueError):
                audit.parsed(broken, plan.tasks.digest(broken))

    def test_duration_bounds(self):
        stamps = [[1 + i * 1_000_000_000] * 3 for i in range(5)]
        gnu = "4.00 1.00 0.50 100 0\n"
        rows = [{"total_seconds": 0.5} for _ in range(3)]
        self.assertEqual(plan.verify_times(stamps, gnu, rows)[-1][0], 4_000_000_000)
        with self.assertRaisesRegex(ValueError, "observer"):
            plan.verify_times(stamps, gnu.replace("4.00", "5.00"), rows)
        with self.assertRaisesRegex(ValueError, "lifetime"):
            plan.verify_times(stamps, gnu, [{"total_seconds": 1}, *rows[1:]])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            plan.verify_times(stamps, gnu, rows[:-1])

    def test_reject_mutated_metadata(self):
        info = {
            "capacity": 128,
            "profile": "w3",
            "calls": [2, 8],
            "flags": plan.flags("w3", 128),
        }
        audit.same_info(info | {"measurements": []}, info)
        for k, v in (
            ("capacity", 128.0),
            ("profile", "bf16"),
            ("calls", [8, 2]),
            ("flags", plan.flags("w3", 512)),
        ):
            with self.assertRaisesRegex(ValueError, "settings"):
                audit.same_info(info | {k: v}, info)

    def test_guard_on_reported_variant(self):
        ids = [101, 248044]
        ex = {
            "ids": ids,
            "gold": {"output": plan.tasks.digest(b"[101, 248044]")},
            "prompt": [1],
            "text": "x",
        }
        rec = {
            "prompt_tokens": 1,
            "generated_ids": ids,
            "text": "x",
            "eos": True,
            "engine": "stream",
            "profile": "lossless-plus",
            "screen_head": False,
            "screen_bits": None,
            "prompt_ids": True,
            "thinking": False,
            "rust_choice": True,
            "code_lookup": True,
            "proposal_depth": 7,
            "device_preflight": True,
            "linked_shared": True,
            "choice_calls": 1,
            "verification_blocks": 1,
            "choice_bytes": 1,
            "ttft_seconds": 1.0,
            "total_seconds": 2.0,
        }
        plan.verify_line(rec, ex, "bf16", 128)
        large = rec | {"cycle_width": 512, "cycles256": 0, "cycles512": 0}
        plan.verify_line(large, ex, "bf16", 512)
        for k, v in (
            ("generated_ids", [102, 248044]),
            ("text", "y"),
            ("rust_choice", False),
            ("screen_head", True),
            ("device_preflight", False),
            ("cycles1024", 0),
            ("choice_calls", 0),
            ("cycle_width", 128),
            ("ttft_seconds", 3.0),
        ):
            changed = copy.deepcopy(large)
            changed[k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                plan.verify_line(changed, ex, "bf16", 512)


if __name__ == "__main__":
    unittest.main()
