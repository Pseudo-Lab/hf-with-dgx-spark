"""Check the counterbalanced order and compare token, score and state fingerprints."""

import copy
import unittest

import check_hf_row_answers as a


class TestRows(unittest.TestCase):
    def setUp(self):
        self.anchor = a.ev.read(a.pf.OUT / a.pf.filename(3))

    def test_options(self):
        self.assertEqual(
            [a.widths(i) for i in a.panels.INDICES], [(64, 128)] * 2 + [(128, 64)] * 2
        )
        self.assertEqual(a.keys(0), ("16384-table", "16384-explain", "32768-table"))
        self.assertEqual(a.keys(0), a.keys(7)[::-1])
        for i in (-1, True, 2, False, 8):
            with self.assertRaises(ValueError):
                a.widths(i)
        for w in (0, 32, 95, 127, 129, 128.0):
            with self.assertRaises(ValueError):
                a.launches("w3", w)

    def test_launches(self):
        self.assertEqual(
            a.launches("w3", 128), {"w3_rows128_up": 40, "w3_rows128_down": 40}
        )
        self.assertEqual(
            a.launches("staged", 64),
            {"exp_fused_long_up": 40, "exp_fused_long_down": 40},
        )

    def test_trace(self):
        d = copy.deepcopy(self.anchor)
        d["startup"] = [
            {
                "prompt_tokens": a.pf.LENGTHS[k],
                "prompt_rows_requested": 128,
                "prompt_rows_layers": count,
                "generated_ids": [d["prompt"][k]["id"]],
            }
            for k, count in (("conv", 0), ("pp1", 40))
        ]
        d["inputs"] = {k: d["prompt"][k]["input"] for k in a.KEYS}
        d["answer"] = {k: d["answer"][k] for k in a.KEYS}
        for name in ("prompt", "events"):
            d[name] = {"cut": d[name]["cut"]}
        d["comparisons"] = [
            {"key": k, "width": w, "launches": a.launches("staged", w)}
            for k in a.KEYS
            for w in (64, 128)
        ]
        prior = {c["key"]: c for c in d["complete"]}
        d["complete"] = [
            prior[k] | {"width": w, "trial": t}
            for k in a.KEYS
            for t, order in enumerate(((64, 128), (128, 64)))
            for w in order
        ]
        r = a.trace(d, 3, self.anchor)
        s = a.stage([r, r], a.KEYS)
        self.assertEqual(s["total"]["ratio"], 1)
        self.assertEqual(s["total"]["pairs"], 12)
        for path in (
            ("answer", a.KEYS[0], "logits"),
            ("answer", a.KEYS[1], "cache"),
            ("complete", 1, "output"),
            ("complete", 2, "width"),
            ("comparisons", 4, "launches"),
            ("startup", 1, "prompt_rows_layers"),
            ("events", "cut", "exp_fused_long_up"),
        ):
            changed = copy.deepcopy(d)
            x, y, k = path
            changed[x][y][k] = 0
            with self.subTest(path=path), self.assertRaises(ValueError):
                a.trace(changed, 3, self.anchor)


if __name__ == "__main__":
    unittest.main()
