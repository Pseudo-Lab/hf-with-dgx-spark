"""Unit checks of the process observer. Does not execute a model."""

import sys
import tempfile
import unittest
from pathlib import Path

import launch_plan as plan
import run_launch


class LaunchTests(unittest.TestCase):
    def test_launch_order(self):
        self.assertEqual(plan.CAPS, (1024, 512, 128, 128, 512, 1024))
        for brand in plan.PROFILES:
            self.assertEqual(
                plan.flags(brand, 1024), [*plan.edit.FLAGS[brand], "--rust-choice"]
            )
            small = plan.flags(brand, 128)
            self.assertEqual(small[:4], ["--spark", brand, "--cycle-width", "128"])
            self.assertEqual(plan.flags(brand, 512), small[:3] + ["512"] + small[4:])
            self.assertNotIn("--spark-1024", small)
            self.assertNotIn("--screen-head", small)
            for f in (
                "--code-lookup",
                "--rust-choice",
                "--device-preflight",
                "--linked-commit",
                "--compact-draft-graphs",
            ):
                self.assertEqual(small.count(f), 1)
            self.assertEqual("--ahead-grams" in small, brand == "bf16")
            self.assertEqual("--w3-narrow" in small, brand == "w3")

    def test_args(self):
        for profile in plan.PROFILES:
            for cap in (128, 512, 1024):
                root = Path(plan.tasks.REV)
                weights = None if profile == "bf16" else Path("cache")
                ids = [[1, 2, 248319], [20], [400, 101]]
                self.assertEqual(
                    plan.command(profile, cap, root, weights, ids)[-5:],
                    ["--max-new-tokens", "6144", "1,2,248319", "20", "400,101"],
                )
                with self.assertRaises(ValueError):
                    plan.command(
                        profile, cap, root, None if weights else Path("cache"), ids
                    )
                for bad in ([], [-1], [248320], [False], ["5"]):
                    with self.assertRaises(ValueError):
                        plan.command(profile, cap, root, weights, [bad])
        for profile, cap in (("native", 128), ("bf16", 128.0), ("w3", 256)):
            with self.assertRaises(ValueError):
                plan.flags(profile, cap)

    @unittest.skipUnless(
        sys.platform == "linux" and Path("/usr/bin/time").exists(),
        "Needs GNU time on Linux",
    )
    def test_linux_observer(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            # A real external child tests pipe boundaries and GNU time parsing.
            script = "for i in range(3): print('x'*100000+str(i),flush=True)"
            raw, stamps, clock = run_launch.observe(
                [sys.executable, "-BESc", script], d, d / "err"
            )
            self.assertEqual(
                raw, b"".join(b"x" * 100000 + str(i).encode() + b"\n" for i in range(3))
            )
            self.assertEqual(len(plan.elapsed(stamps)), 4)
            self.assertLess(
                abs(plan.gnu_ns(clock) - plan.elapsed(stamps)[-1][0]), 100_000_000
            )
            for bad in (clock.rstrip(), clock + clock, clock[:-2] + "2\n", "-" + clock):
                with self.assertRaises(ValueError):
                    plan.gnu_ns(bad)
            for bad in (
                stamps[:-1],
                list(reversed(stamps)),
                [stamps[0], *stamps[2:3], *stamps[2:]],
            ):
                with self.assertRaises(ValueError):
                    plan.elapsed(bad)
            broken = [z.copy() for z in stamps]
            broken[-1][-1] += 2_000_000_000
            with self.assertRaises(ValueError):
                plan.elapsed(broken)

    @unittest.skipUnless(
        sys.platform == "linux" and Path("/usr/bin/time").exists(),
        "Needs GNU time on Linux",
    )
    def test_process_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            with self.assertRaisesRegex(ValueError, "unsuccessfully"):
                run_launch.observe(
                    [sys.executable, "-BESc", "raise SystemExit(2)"], d, d / "err"
                )

    def test_counter_binding(self):
        trace = [[2, 1, 0, 0, None], [127, 127, 4, 126, 8]]
        count = {
            "choice_calls": 2,
            "verification_blocks": 2,
            "proposals": 129,
            "matches": 4,
            "verified_proposals": 128,
            "copied_proposals": 126,
            "prompt_blocks": 1,
            "prompt_proposals": 127,
            "prompt_matches": 4,
            "octet_blocks": 1,
        }
        plan.verify_trace(count, trace, 128)
        for key, value in count.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                plan.verify_trace(count | {key: value + 1}, trace, 128)
        with self.assertRaises(ValueError):
            plan.verify_trace(count, trace, 64)


if __name__ == "__main__":
    unittest.main()
