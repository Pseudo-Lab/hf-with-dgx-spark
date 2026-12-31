"""Check repeated tags, pairing, interval and exclusion rules."""

import unittest
from copy import deepcopy

import w3_public_order as probe


def data():
    runs = []
    for i, mode in enumerate("DCCD"):
        samples = []
        for tag in (1, 2):
            for j in range(12):
                speed = 1.0
                if mode == "C" and j in probe.EXCLUDED:
                    speed = 2.0
                if i == 2 and j == 1:
                    speed = 0.5
                samples.append(
                    {
                        "tag": f"c1r{tag}n{j}",
                        "output_tokens": 512,
                        "output_sha256": str(j),
                        "ids_sha256": str(j),
                        "decode_tok_s": speed * 511,
                        "total_ms": 1024 / speed,
                    }
                )
        runs.append({"method": mode, "public": {"samples": samples}})
    return runs


class W3Order(unittest.TestCase):
    def test_group(self):
        pairs = probe.rows(data())
        d = probe.summarize(pairs, list(range(12)), "decode_s")
        self.assertAlmostEqual(d["ratio"], 24 / 21)
        self.assertEqual(d["wins"], [4, 4])
        self.assertEqual(d["both"], 4)
        self.assertEqual(d["pooled_wins"], 4)
        self.assertEqual(d["order_ratios"], [12 / 10, 12 / 11])
        self.assertEqual(d["questions"]["1"], [1.0, 0.5])
        j = probe.summarize(pairs, [2, 3, 4], "total_s")
        self.assertEqual(j["interval"], [1.0, 1.0])

    def test_no_order_or_pair_drift(self):
        x = data()
        with self.assertRaisesRegex(ValueError, "Wrong crossover"):
            probe.rows(x[1:])
        for key in ("tag", "output_sha256", "ids_sha256", "output_tokens"):
            z = deepcopy(x)
            z[1]["public"]["samples"][6][key] = None
            with self.assertRaises(ValueError):
                probe.rows(z)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            probe.summarize(probe.rows(x), [1, 1], "decode_s")


if __name__ == "__main__":
    unittest.main()
