"""Numerical checks for the data-free nonlinear moment model. CPU PyTorch only."""

import math
import unittest

import numpy as np
import torch

import expert_moments as linear
import silu_moments as m


class Moments(unittest.TestCase):
    def test_streams(self):
        w = torch.zeros(8192, dtype=torch.bfloat16)
        x = m.incoming(w)
        self.assertTrue((x == 0.25).all())
        w[:2048] = -1
        self.assertTrue((m.incoming(w) == math.sqrt(3) / 8).all())

    def test_odd(self):
        sigma = torch.tensor([0, 0.125, 0.5, 1], dtype=torch.float64)
        c = m.coeff(sigma)
        self.assertTrue((c[:, 0] == 0).all())
        self.assertTrue((c[1] == sigma / 2).all())
        self.assertTrue((c[3::2] == 0).all())
        for k, n in [(0, 6), (3, 3), (3, True), (4, 256)]:
            with self.assertRaises(ValueError):
                m.coeff(sigma, k, n)
        for bad in [-sigma, sigma[:, None], sigma.float(), sigma + math.nan]:
            with self.assertRaises(ValueError):
                m.coeff(bad)

    def test_direct(self):
        # Independent 2-D quadrature evaluates the nonlinear function itself.
        # Test parallel, antiparallel, orthogonal, zero and oblique projections.
        z, w = map(torch.from_numpy, np.polynomial.hermite_e.hermegauss(96))
        xy = torch.cartesian_prod(z, z)
        p = torch.outer(w, w).flatten() / (2 * math.pi)
        a = torch.tensor(
            [[0, 0], [0.6, 0], [0, 0.5], [-0.55, 0], [0.3, -0.4], [0.6, 0.8]],
            dtype=z.dtype,
        )
        b = torch.tensor(
            [
                [0.8, 0.2],
                [0.1, -0.2],
                [-0.8, 0.6],
                [0.25, 0.25],
                [0.25, -0.5],
                [1.0, 0.6],
            ],
            dtype=z.dtype,
        )
        f = torch.nn.functional.silu(a @ xy.T) * (b @ xy.T)
        g = torch.nn.functional.silu(b @ xy.T) * (a @ xy.T)
        left = m.project(a, b, 48, 112)
        right = m.project(b, a, 48, 112)
        for y, s in ((f, left), (g, right)):
            actual = m.cross(left, s)
            torch.testing.assert_close(actual, (p * f) @ y.T, rtol=5e-10, atol=2e-11)
            torch.testing.assert_close(actual, m.cross(s, left).T)
        self.assertGreaterEqual(
            torch.linalg.eigvalsh(m.cross(left, left)).min().item(), -1e-14
        )

    def test_linear(self):
        seed = torch.Generator().manual_seed(193)
        a, b, x, y = torch.randn(4, 5, 9, dtype=torch.float64, generator=seed)
        pairs = [m.project(l, r, 6, 32) for l, r in ((a, b), (x, y))]
        for _, _, c in pairs:
            c[::2] = 0
        torch.testing.assert_close(
            m.cross(*pairs) * 4, linear.cross(a, b, x, y), atol=1e-12, rtol=1e-12
        )

    def test_fit(self):
        rng = torch.Generator().manual_seed(81)
        up = torch.randn((256, 12), generator=rng) / 10
        v = torch.randn((36, 128), generator=rng)
        prior = m.prior(up, up, v, torch.ones(12))
        ref, own, dot = linear.energy(prior, v)
        torch.testing.assert_close(ref, own)
        torch.testing.assert_close(own, dot)
        prior = m.prior(up, up + 0.015, v, torch.ones(12))
        s = torch.ones(36, 1, dtype=torch.float16)
        c = torch.ones(128, dtype=torch.float16)
        results = [
            linear.render(v, s, c),
            *[m.joint(prior, v, s, c, cycles=k)[2] for k in (1, 3)],
        ]
        loss = []
        for out in results:
            ref, own, dot = linear.energy(prior, out)
            loss.append((ref + own - 2 * dot).sum().item())
        self.assertEqual(loss, sorted(loss, reverse=True))
        self.assertGreater(loss[0], loss[1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
