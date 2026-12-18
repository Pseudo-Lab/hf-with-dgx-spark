"""The quick review commands must not weaken full offline verification."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import verify


class Review(unittest.TestCase):
    def test_inventory(self):
        self.assertIs(verify.select(None), verify.CHECKS)
        self.assertEqual(len(set(verify.CHECKS)), len(verify.CHECKS))
        for root, name, *_ in verify.CHECKS:
            self.assertTrue((root / name).is_file(), name)
        for group in verify.FOCUS:
            tasks = verify.select(group)
            self.assertGreater(len(tasks), 0)
            self.assertLess(len(tasks), len(verify.CHECKS))
            self.assertEqual(tasks, tuple(t for t in verify.CHECKS if t in tasks))
        for name in ("hf", "quality"):
            with (
                patch.object(verify, "CHECKS", ()),
                self.assertRaisesRegex(ValueError, "(registered|Missing)"),
            ):
                verify.select(name)

    def test_read_only_list(self):
        log = io.StringIO()
        with patch.object(verify.subprocess, "run") as run, redirect_stdout(log):
            self.assertEqual(0, verify.run(True, "loading", list_only=True))
            run.assert_not_called()
        rows = log.getvalue().splitlines()
        self.assertNotIn(str(verify.BASE.parent), log.getvalue())
        self.assertEqual(len(rows), len(verify.select("loading")))
        self.assertIn(
            "kernels/gb10-qwen4-lowbit/expert_restore_check.py reports/qwen4-gb10/gb10-01/host-grams --host --git",
            rows,
        )
        self.assertNotIn("passed", log.getvalue())

    def test_failure_is_not_a_pass(self):
        out, err = io.StringIO(), io.StringIO()
        failure = SimpleNamespace(returncode=1, stderr="failed sample", stdout="")
        success = SimpleNamespace(returncode=0, stderr="", stdout="")
        jobs = verify.select("attention")
        with (
            patch.object(
                verify.subprocess,
                "run",
                side_effect=[failure] + [success] * (len(jobs) - 1),
            ) as run,
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            self.assertEqual(1, verify.run(False, "attention"))
        self.assertEqual(run.call_count, len(jobs))
        self.assertIn("failed sample", err.getvalue())
        self.assertIn(f"attention subset {len(jobs) - 1}/{len(jobs)}", out.getvalue())
        for call in run.call_args_list:
            self.assertNotIn("--git", call.args[0])
            self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(call.kwargs["env"]["HF_HUB_OFFLINE"], "1")


if __name__ == "__main__":
    unittest.main()
