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
        panels["walsh35"][0]["ids_sha256"] = "f" * 64
        self.assertRaises(ValueError, w.contrast, panels)


if __name__ == "__main__":
    unittest.main()
