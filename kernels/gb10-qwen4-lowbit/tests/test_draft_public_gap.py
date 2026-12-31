"""Tokens delivered per reported round must use the actual output budget."""

import unittest

import draft_public_gap as g


def row(rounds=200, matched=311, rate=100):
    return {
        "output_tokens": 512,
        "stop": "length",
        "rounds": rounds,
        "matched": matched,
        "decode_tok_s": rate,
        "total_ms": 5200,
    }


class GapTests(unittest.TestCase):
    def test_end(self):
        for change in (-1, 0, 5):
            data = g.summarize([row(matched=311 + change)])
            self.assertEqual(data["end_difference"], change)
            self.assertEqual(data["tokens_per_round"], 511 / 200)
            self.assertEqual(data["decode"], 100)
            self.assertAlmostEqual(data["ms_per_round"], 25.55)
        for bad in (
            row(rounds=True),
            row(rounds=0),
            row(matched=309),
            row(matched=330),
            row() | {"output_tokens": 511},
        ):
            with self.assertRaises(ValueError):
                g.summarize([bad])

    def test_weighted(self):
        first = row()
        second = row(rounds=300, matched=211, rate=50)
        d = g.summarize([first, second])
        self.assertEqual(d["tokens_per_round"], 1022 / 500)
        self.assertAlmostEqual(d["decode"], 200 / 3)

    def test_ratios(self):
        def panel(r, m, s):
            return [
                row(r, m, s) | {"tag": f"c1r{i}n{j}"} for i in (1, 2) for j in range(12)
            ]

        d = g.compare(panel(200, 310, 100), panel(250, 264, 80))
        self.assertEqual(d["relative_tokens_per_round"], 1.25)
        self.assertAlmostEqual(d["relative_rounds_per_second"], 1)
        self.assertEqual(d["decode"]["primary_faster_prompts"], 12)


if __name__ == "__main__":
    unittest.main()
