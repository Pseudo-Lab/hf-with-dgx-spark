"""Distribution accounting, raw zero bits and malformed reference guards, CPU only."""

import copy
import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_fidelity_check as check
import spark_fidelity_run as run


class Fidelity(unittest.TestCase):
    def setUp(self):
        self.a = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [2.0, 1.0]], dtype=torch.bfloat16
        )
        self.t = torch.tensor([0, 0, 0])

    def test_raw_zero(self):
        x = self.a.clone()
        x[0, 1] = -0.0
        v = run.evaluate(self.a, x, self.t)
        self.assertEqual(
            [v[k] for k in ("kl", "tv", "agree", "true", "different")],
            [0.0, 0.0, 3, 2, 1],
        )
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            check.metrics(v, 3, 2, exact=True)

    def test_alignment(self):
        v = run.evaluate(self.a, self.a.flip(1), self.t)
        check.metrics(v, 3, 2, exact=False)
        self.assertAlmostEqual(v["nll"], 3 * math.log1p(math.exp(-1)) + 2)
        self.assertAlmostEqual(v["kl"], 3 * math.tanh(0.5))
        self.assertAlmostEqual(v["tv"], 3 * math.tanh(0.5))
        self.assertEqual(
            [v[k] for k in ("wins", "losses", "true", "agree")], [1, 2, 1, 0]
        )
        for k, vv in [
            ("losses", 0),
            ("different", 2),
            ("tv", 3.01),
            ("kl", -1e-3),
            ("nll", float("nan")),
        ]:
            bad = copy.copy(v)
            bad[k] = vv
            with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                check.metrics(bad, 3, 2, exact=False)

    def test_shifted_loader(self):
        hidden = torch.cat(
            [
                torch.zeros(31, 2, dtype=torch.bfloat16),
                self.a,
                torch.ones(1, 2, dtype=torch.bfloat16),
            ]
        )
        y = torch.cat([torch.ones(32, dtype=torch.int64), self.t])
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(run.ev, "V", 2),
            patch.object(check, "BLOCK", 2),
        ):
            path = Path(t) / "raw"
            with path.open("xb") as f:
                v = run.score(torch.nn.Identity(), hidden, None, y, f, True)
            self.assertEqual(
                v["logits"],
                hashlib.sha256(self.a.view(torch.uint8).numpy()).hexdigest(),
            )
            self.assertEqual(v["true"], 2)
            with path.open("rb") as f:
                other = run.score(
                    torch.nn.Identity(), hidden, hidden.clone(), y, f, False
                )
            self.assertEqual(v, other)
            raw = path.read_bytes()
            for new in (raw + b"x", raw[:-1]):
                path.write_bytes(new)
                with (
                    path.open("rb") as f,
                    self.assertRaises((ValueError, AssertionError, RuntimeError)),
                ):
                    run.score(torch.nn.Identity(), hidden, None, y, f, False)

    def test_dispatch(self):
        calls = {
            "scan": {"delta_scan": 30},
            "delta": {"fused_delta_prepare": 30},
            "join": {"residual_norm": 79, "consumed": 79},
            "qsa": {},
        }
        check.dispatch(check.REF, 2048, {})
        for p in (check.EXACT, *check.LOW):
            check.dispatch(p, 2048, calls)
            for item in (
                {**calls, "join": {}},
                {**calls, "join": {"residual_norm": 79}},
            ):
                with self.assertRaises(ValueError):
                    check.dispatch(p, 2048, item)
            with self.assertRaises(ValueError):
                check.dispatch(p, 2049, calls)
            check.dispatch(p, 2049, {**calls, "qsa": {"attend_sparse": 10}})

    def test_bootstrap(self):
        rows = [{"nll": float(i), "count": i} for i in range(1, 47)]
        other = [{"nll": float(i) * 2, "count": i} for i in range(1, 47)]
        self.assertEqual(check.bootstrap(other, rows, 100), [1.0, 1.0])
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            check.bootstrap(other[:1], rows[:1], 100)
