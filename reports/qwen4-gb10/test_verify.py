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
        for name in ("hf", "quality", "team"):
            with (
                patch.object(verify, "CHECKS", ()),
                self.assertRaisesRegex(ValueError, "(registered|Missing)"),
            ):
                verify.select(name)

    def test_team_is_offline_and_scoped_to_review_files(self):
        team = verify.BASE.parent / "docs" / "team-review"
        chosen = verify.select("team")
        self.assertIn((team, "test_review.py", None), chosen)
        self.assertIn((team / "vae", "verify_vae.py", None), chosen)
        self.assertTrue(set(chosen) <= set(verify.select("hf")))
        for root, name, history, *_ in chosen:
            self.assertTrue(root.is_relative_to(team))
            self.assertIsNone(history)
            self.assertNotIn(name, ("check_flash_hub.py", "check_prefill_patch.py"))

    def test_quality_includes_the_displayed_comparisons(self):
        checks = verify.select("quality")
        names = {row[:2] for row in checks}
        self.assertIn((verify.LOWBIT, "mix23_model_check.py"), names)
        self.assertIn((verify.DATA.parent, "quant_choices.py"), names)
        self.assertIn((verify.DATA.parent, "quant_family.py"), names)
        self.assertIn((verify.DATA.parent, "test_quant_packets.py"), names)
        # A same-named program in the wrong directory cannot satisfy a report check.
        changed = tuple(
            (verify.LOWBIT, *row[1:]) if row[1] == "quant_family.py" else row
            for row in verify.CHECKS
        )
        with (
            patch.object(verify, "CHECKS", changed),
            self.assertRaisesRegex(ValueError, "quant_family"),
        ):
            verify.select("quality")

    def test_summary_is_bound_to_the_specific_experiment(self):
        chosen = verify.select("summary")
        self.assertCountEqual(chosen, verify.SUMMARY)
        need = (verify.LOWBIT, "rust_check.py", "--git", "--attn-proj")
        self.assertIn(need, chosen)
        rest = tuple(t for t in verify.CHECKS if t != need)
        self.assertIn((verify.LOWBIT, "rust_check.py", "--git"), rest)
        with (
            patch.object(verify, "CHECKS", rest),
            self.assertRaisesRegex(ValueError, "rust_check"),
        ):
            verify.select("summary")

    def test_products_check_both_capture_sets_and_only_products(self):
        chosen = verify.select("products")
        self.assertEqual(
            chosen, tuple(t for t in verify.CHECKS if t[0] == verify.PRODUCTS)
        )
        self.assertTrue(set(chosen) <= set(verify.select("quality")))
        self.assertTrue(set(chosen) <= set(verify.select("summary")))
        required = (
            (verify.PRODUCTS, "audit.py", "--git"),
            (verify.PRODUCTS, "audit_handoff.py", "--git"),
            (verify.PRODUCTS, "captures.py", None),
            (verify.PRODUCTS, "captures.py", None, "--handoff"),
            (verify.PRODUCTS, "precision.py", None),
        )
        for need in required:
            self.assertIn(need, chosen)
            altered = tuple(row for row in verify.CHECKS if row != need)
            with (
                self.subTest(missing=need),
                patch.object(verify, "CHECKS", altered),
                self.assertRaisesRegex(ValueError, "product"),
            ):
                verify.select("products")
        for extra in (required[0], (verify.PRODUCTS, "captures.py", None, "--other")):
            with (
                patch.object(verify, "CHECKS", (*verify.CHECKS, extra)),
                self.assertRaisesRegex(ValueError, "product"),
            ):
                verify.select("products")

    def test_product_list_does_not_launch_inference(self):
        log = io.StringIO()
        with patch.object(verify.subprocess, "run") as run, redirect_stdout(log):
            self.assertEqual(verify.run(True, "products", list_only=True), 0)
            run.assert_not_called()
        lines = log.getvalue().splitlines()
        prefix = "experiments/qwen4-products/"
        self.assertTrue(all(s.startswith(prefix) for s in lines))
        self.assertIn(prefix + "audit_handoff.py --git", lines)
        self.assertIn(prefix + "captures.py --handoff", lines)
        self.assertIn(prefix + "captures.py", lines)
        self.assertEqual(len(lines), len(verify.select("products")))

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

    def test_parallel_order_and_failures(self):
        from threading import Event

        rows = verify.select("attention")[:4]
        names = ["check0.py", "check1.py", "check2.py", "check3.py"]
        rows = tuple(
            (row[0], name, "--git", "--test")
            for row, name in zip(rows, names, strict=True)
        )
        gate = Event()

        def attempt(cmd, **kwargs):
            self.assertEqual(cmd[:4], [verify.sys.executable, "-B", "-E", "-S"])
            self.assertEqual(cmd[5:], ["--test", "--git"])
            for key, value in {
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_TERMINAL_PROMPT": "0",
            }.items():
                self.assertEqual(kwargs["env"][key], value)
            if cmd[4] == names[0]:
                self.assertTrue(gate.wait(5))
                return SimpleNamespace(returncode=2, stderr="", stdout="first failure")
            if cmd[4] == names[1]:
                gate.set()
                return SimpleNamespace(returncode=0, stderr="", stdout="data")
            if cmd[4] == names[2]:
                raise FileNotFoundError("missing directory")
            return SimpleNamespace(returncode=-9, stderr="", stdout="")

        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(verify, "select", return_value=rows),
            patch.object(verify.subprocess, "run", side_effect=attempt) as run,
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            self.assertEqual(1, verify.run(True, jobs=2))
        self.assertEqual(run.call_count, 4)
        self.assertEqual(
            err.getvalue().splitlines(),
            ["first failure", "missing directory", "Exit -9"],
        )
        log = out.getvalue().splitlines()
        self.assertEqual(log[-1], "1/4 checks passed")
        self.assertEqual(
            [row.split()[0] for row in log[:-1]], ["FAIL", "PASS", "FAIL", "FAIL"]
        )
        for row, name in zip(log[:-1], names, strict=True):
            self.assertTrue(row.endswith("/" + name + " --test --git"))

    def test_parallel_list_and_invalid_jobs(self):
        with (
            patch.object(verify, "ThreadPoolExecutor") as pool,
            patch.object(verify.subprocess, "run") as run,
        ):
            for jobs in (-1, 0, 1.5, True):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    verify.run(True, "hf", jobs=jobs)
            logs = []
            for jobs in (1, 4):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(
                        0, verify.run(False, "hf", jobs=jobs, list_only=True)
                    )
                logs.append(out.getvalue())
            self.assertTrue(logs[0])
            self.assertEqual(*logs)
            pool.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
