"""Exercise the benchmark's reference checks and timing selection on CPU."""

import contextlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sweep


class ReplayTests(unittest.TestCase):
    def setUp(self):
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        self.native = torch.ones(1, 1, 1, 1)
        self.lse = torch.zeros(1, 1, 1)
        idx = torch.tensor([0])
        inputs = (self.native,) * 3 + (False,)
        reference = (idx, idx, idx, self.native.double(), self.lse.double())
        patches.enter_context(patch.object(sweep, "make_reference", return_value=(inputs, reference)))
        self.event = patches.enter_context(patch.object(sweep, "event_us", return_value=150))
        for name in ("synchronize", "reset_peak_memory_stats", "memory_allocated", "max_memory_allocated"):
            patches.enter_context(patch.object(torch.cuda, name, return_value=0))
        patches.enter_context(patch.object(torch._dynamo, "reset"))
        patches.enter_context(patch.object(torch.compiler, "cudagraph_mark_step_begin"))
        patches.enter_context(patch.object(torch.cuda, "graph", return_value=contextlib.nullcontext()))
        self.graph = patches.enter_context(patch.object(torch.cuda, "CUDAGraph")).return_value

    def measure(self, mode, value, replay=None, check_only=False):
        case = {"id": "case", "shape": [1] * 7, "dtype": "fp16", "methods": ["hf_stock"]}
        raw = {"hf_stock": lambda *args: (self.native, self.lse)}
        observed = torch.full_like(self.native, value)
        if replay is not None:
            self.graph.replay.side_effect = lambda: observed.fill_(replay)
        timed = {"hf_stock": lambda *args: observed}
        return sweep.measure(case, mode, 1, 2, raw, timed, correctness_only=check_only)["results"]["hf_stock"]

    def test_eager_records_replay_error_separately(self):
        result = self.measure("eager", 1.0002, replay=1.0005)
        self.assertEqual(result["native_output_relative_l2"], 0)
        self.assertEqual(result["native_lse_max_abs"], 0)
        self.assertAlmostEqual(result["mode_output_relative_l2"], 0.0002, places=6)
        self.assertAlmostEqual(result["replay_output_relative_l2"], 0.0005, places=6)
        self.assertEqual(result["output_relative_l2"], result["replay_output_relative_l2"])
        self.assertEqual(len(result["us"]), 2)
        self.assertIs(self.event.call_args.args[0], self.graph.replay)

    def test_finite_but_wrong_replay_never_timed(self):
        result = self.measure("eager", 1, replay=0)
        self.assertEqual((result["status"], result["stage"]), ("error", "graph_reference"))
        self.assertIn("relative L2=1.0", result["error"])
        self.assertEqual(self.event.call_count, 1)  # Eager depth calibration only.

    def test_compiled_caller_error(self):
        result = self.measure("default", 1.0005, check_only=True)
        self.assertIsNone(result["replay_output_relative_l2"])
        self.assertAlmostEqual(result["output_relative_l2"], 0.0005, places=6)
        bad = self.measure("default", 1.125)
        self.assertEqual((bad["status"], bad["stage"]), ("error", "mode_reference"))
        self.event.assert_not_called()

    def test_native_requires_lse(self):
        self.lse = None
        bad = self.measure("eager", 1)
        self.assertEqual((bad["status"], bad["stage"]), ("error", "native_reference"))
        self.event.assert_not_called()
