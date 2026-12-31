"""Small closed forms, exact finite sums and limiting cases of the router prior."""

import itertools
import math
import unittest

import torch

import expert_moments
import router_moments as model


class TestModel(unittest.TestCase):
    def test_symmetric(self):
        p, a, b = model.selection(1.0)
        self.assertAlmostEqual(p, 8 / 256, places=12)
        self.assertGreater(a, 1.0)
        self.assertGreater(b, a * a)
        for top in (1, 2):
            vals = model.selection(1.0, experts=2, top=top)
            for z, v in zip(vals, (top / 2, 1.0, 3.0), strict=True):
                self.assertAlmostEqual(z, v, places=11)

    def test_quadrature(self):
        for ratio in (0.59, 1.6):
            a = model.selection(ratio)
            b = model.selection(ratio, steps=9600)
            self.assertTrue(
                all(
                    math.isclose(x, y, rel_tol=1.0e-10)
                    for x, y in zip(a, b, strict=True)
                )
            )

    def test_geometry(self):
        w = torch.arange(32, dtype=torch.float64).view(4, 8)
        g = torch.linspace(1, 2, 8, dtype=torch.float64)
        a, r = model.geometry(w, g, 1)
        b, s = model.geometry(w + torch.arange(8), g, 1)
        torch.testing.assert_close(a, b)
        self.assertAlmostEqual(r, s)
        for bad in (True, -1, 4):
            with self.assertRaises(ValueError):
                model.geometry(w, g, bad)
        with self.assertRaises(ValueError):
            model.geometry(w * 0, g, 0)
        with self.assertRaises(ValueError):
            model.selection(float("nan"))

    def test_noncentral(self):
        # Two-point asymmetric axis and independent three-point Gaussian
        # rules integrate all required powers exactly (including odd ones).
        gen = torch.Generator().manual_seed(391)
        a, b, x, y = (
            torch.randn(n, 3, dtype=torch.float64, generator=gen) for n in (4, 4, 5, 5)
        )
        basis = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, generator=gen)).Q
        cond = ((1, 0.25), (2, 0.75))
        normal = ((-math.sqrt(3), 1 / 6), (0.0, 2 / 3), (math.sqrt(3), 1 / 6))
        expected = 0.0
        for samples in itertools.product(cond, normal, normal):
            v, w = zip(*samples, strict=True)
            z = basis @ torch.tensor(v, dtype=torch.float64)
            expected = expected + math.prod(w) * torch.outer(
                (a @ z) * (b @ z), (x @ z) * (y @ z)
            )
        actual = model.cross(a, b, x, y, basis[:, 0], 3.25, 12.25)
        torch.testing.assert_close(actual, expected, atol=1.0e-12, rtol=1.0e-12)
        torch.testing.assert_close(
            model.cross(a, b, x, y, basis[:, 0], 1.0, 3.0),
            expert_moments.cross(a, b, x, y),
        )
        with self.assertRaises(ValueError):
            model.cross(a, b, x, y, basis[:, 0], 2.0, 3.0)


if __name__ == "__main__":
    unittest.main()
