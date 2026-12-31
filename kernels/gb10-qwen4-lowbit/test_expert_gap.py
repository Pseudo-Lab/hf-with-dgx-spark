"""Keep the peer's single pass and the two tags of each question distinct."""

import copy
import unittest

import expert_gap as m


def panel():
    base = m.ev.read(m.panel.ROOT / "public-reference.json")["public"]
    external = m.gap.peer(m.panel.ROOT / "community/hibana-fast-12.json", base)
    return {
        "round_trip": copy.deepcopy(external) + copy.deepcopy(external),
        "hibana": external,
    }


class Pairing(unittest.TestCase):
    def test_identical(self):
        v = m.pairs(panel())["round_trip/hibana"]
        self.assertEqual(v["same_outputs_24"], 24)
        self.assertAlmostEqual(v["all"]["primary_over_row"], 1.0)
        self.assertAlmostEqual(v["relative_tokens_per_round"], 1.0)
        self.assertAlmostEqual(v["relative_rounds_per_second"], 1.0)

    def test_one_changed_answer(self):
        a = panel()
        for i in (2, 26):
            a["round_trip"][i]["output_sha256"] = "9" * 64
        self.assertEqual(m.pairs(a)["round_trip/hibana"]["same_outputs_24"], 23)

    def test_partial_repeat(self):
        a = panel()
        a["round_trip"].pop()
        with self.assertRaises(ValueError):
            m.pairs(a)

    def test_hidden_difference(self):
        a = panel()
        a["round_trip"][31]["matched"] -= 1
        with self.assertRaises(ValueError):
            m.pairs(a)

    def test_wrong_inputs(self):
        a = panel()
        a["hibana"][3]["ids_sha256"] = "4" * 64
        with self.assertRaises(ValueError):
            m.pairs(a)


if __name__ == "__main__":
    unittest.main()
