"""Use the published pair controls to test fixed-size quality accounting."""

import unittest

import walsh_contrasts as w


def rows(bits):
    d = w.ev.read(w.model.OUT / f"model{bits}.json")
    return [a["result"] for a in d["passes"][0]["answers"]]


class Paired(unittest.TestCase):
    def test_renaming(self):
        self.assertEqual(tuple(w.NAMES), w.effects.NAMES)
        self.assertEqual(tuple(w.EFFECTS), tuple(w.effects.WEIGHTS))
        self.assertRaises(ValueError, w.contrast, {})
        self.assertEqual(w.names(False), (w.NAMES, w.EFFECTS))
        self.assertRaises(ValueError, w.policies, False, True)
        crossed, terms = w.names(True, True)
        self.assertEqual(crossed["scalar25"], "walsh128_2875")
        self.assertEqual(crossed["pair35"], "cross128_3875")
        self.assertEqual(terms["pair_at_35"], "cross128_at_3875")
        labels, tests = w.names(True)
        self.assertEqual(labels["scalar25"], "sign128_2875")
        self.assertEqual(labels["pair35"], "walsh128_3875")
        self.assertEqual(tests["pair_at_25"], "walsh128_at_2875")

    @unittest.skipUnless(
        (w.model.OUT / "model2.json").is_file(), "Needs published controls"
    )
    def test_identity(self):
        panels = {name: rows(int(name[-2])) for name in w.NAMES.values()}
        result = w.contrast(panels)
        for k in ("25", "35"):
            effect = result["effects"]["walsh_at_" + k]
            self.assertEqual(effect["same_output"], 450)
            self.assertEqual(effect["interval_pp"], [0, 0])
        self.assertEqual(result["effects"]["interaction"]["answers"], 0)
        panel2 = {w.names(True)[0][k]: panels[v] for k, v in w.NAMES.items()}
        self.assertRaises(ValueError, w.contrast, panel2)
        other = w.contrast(panel2, expanded=True)
        self.assertEqual(
            other["effects"]["walsh128_at_2875"], result["effects"]["walsh_at_25"]
        )
        self.assertEqual(
            other["effects"]["walsh128_at_3875"], result["effects"]["walsh_at_35"]
        )
        panel3 = {w.names(True, True)[0][k]: panels[v] for k, v in w.NAMES.items()}
        cross = w.contrast(panel3, expanded=True, crossed=True)
        self.assertEqual(
            cross["effects"]["cross128_at_3875"], result["effects"]["walsh_at_35"]
        )
        self.assertRaises(ValueError, w.contrast, panel3, expanded=True)
        panels["walsh35"][0]["ids_sha256"] = "f" * 64
        self.assertRaises(ValueError, w.contrast, panels)


if __name__ == "__main__":
    unittest.main()
