"""Check bootstrapping, alignment of GPU witnesses and build isolation."""

import unittest
from unittest.mock import patch

import expert_quality_check as c


class Quality(unittest.TestCase):
    def test_paired(self):
        a = [
            (n, n, k, n / 4, n / 8, float(2 * n), float(n))
            for n, k in [(4, 2), (100, 90)]
        ]
        b = [(n, n, k + 1, *r) for n, _, k, *r in a]
        with patch.object(c.q, "SAMPLES", 64):
            z, d = c.paired([a, a, b])
        self.assertTrue(all(x == [0, 0] for x in z.values()))
        for v, e in zip(d["agreement"], [0.01, 0.25], strict=True):
            self.assertAlmostEqual(v, e)

    def test_build(self):
        with self.assertRaises(ValueError):
            c.report([{"build": v, "sources": {}} for v in ("a", "a", "b")])

    def test_proof(self):
        mode = "joint"
        witness = {"cases": {"base": {"down": "a"}, "joint": {"down": "b"}}, "up": "c"}
        proof = {
            "cache": "x",
            "factors": "y",
            "bytes": 24907762936,
            "proof": [["a", "b", "c"]],
            "mode": mode,
        }
        with patch.object(
            c, "controls", return_value=({"cache": "x", "verified": "y"}, [witness])
        ):
            c.install(proof, mode, None, False)
            for field, bad in (
                ("mode", "ring-mid"),
                ("proof", [["a", "b", "b"]]),
                ("bytes", 24907762656),
                ("factors", "z"),
            ):
                with self.assertRaises(ValueError):
                    c.install({**proof, field: bad}, mode, None, False)


if __name__ == "__main__":
    unittest.main()
