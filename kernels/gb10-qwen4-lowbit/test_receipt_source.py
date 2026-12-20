"""Do not pool a stochastic run, a skipped option or a different checkpoint."""

import unittest

import receipt_source as c


class Public(unittest.TestCase):
    def setUp(self):
        self.data = c.ev.read(c.OUT / "external.json")

    def reject(self):
        with self.assertRaises(ValueError):
            c.report(self.data)

    def test_summary(self):
        d = c.report(self.data)
        self.assertEqual(
            (d["head"]["greedy"]["tokens"], d["head"]["with_sampling"]["tokens"]),
            (384, 448),
        )
        self.assertAlmostEqual(d["head"]["greedy"]["output_tps"], 35.4234, places=4)

    def test_aggregate(self):
        rows = [{"tokens": x, "tok_s": v, "ttft_s": 0.25} for x, v in ((2, 1), (2, 4))]
        stats = c.pool(rows)
        self.assertEqual(stats["output_tps"], 1.6)
        self.assertAlmostEqual(stats["wall_tps"], 4 / 3)

    def test_arms(self):
        self.data["order"].reverse()
        self.data["order"][1] = "base"
        self.reject()

    def test_seed(self):
        self.data["head"][2:] = self.data["head"][2:][::-1]
        self.reject()

    def test_cached(self):
        self.data["base"][0]["cached_tokens"] = 1
        self.reject()

    def test_mismatch(self):
        self.data["head"][-1]["tok_s"] *= 1.1
        self.reject()


if __name__ == "__main__":
    unittest.main()
