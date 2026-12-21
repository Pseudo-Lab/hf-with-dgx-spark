"""Reject missing kernels, reordered trials and changed Qwen4 outputs."""

import copy
import unittest

import check_hf_value_answers as a


class TestAnswers(unittest.TestCase):
    def setUp(self):
        self.anchor = a.ev.read(a.pf.OUT / a.pf.filename(3))

    def test_order(self):
        self.assertEqual(a.policies(3), ("auto", "values8"))
        self.assertEqual(a.policies(7), a.policies(0)[::-1])
        self.assertEqual(a.qsa(2048, "values8"), {})
        self.assertEqual(a.qsa(30719, "values8"), {"attend_bands8": 10})
        self.assertEqual(a.qsa(30720, "values8"), {"attend_pairs8": 10})
        self.assertEqual(a.qsa(32768, "auto"), {"attend_pairs": 10})
        self.assertIn("values8", a.OPTIONS)
        for n, p in [(0, "auto"), (True, "auto"), (32769, "values8"), (3000, "pairs")]:
            with self.assertRaises(ValueError):
                a.qsa(n, p)

    def test_trace(self):
        d = copy.deepcopy(self.anchor)
        d["startup"] = [
            {
                "prompt_tokens": a.pf.LENGTHS[k],
                "generated_ids": [d["prompt"][k]["id"]],
                "qsa": a.qsa(a.pf.LENGTHS[k], "values8"),
                "qsa_prompt_tiles_requested": "values8",
                "prompt_rows_requested": 128,
                "prompt_rows_layers": count,
            }
            for k, count in (("conv", 0), ("pp1", 40))
        ]
        d["inputs"] = {k: d["prompt"][k]["input"] for k in a.KEYS}
        d["answer"] = {k: d["answer"][k] for k in a.KEYS}
        for field in ("prompt", "events"):
            d[field] = {"cut": d[field]["cut"]}
        d["cut_qsa"] = a.qsa(8154, "values8")
        d["comparisons"] = [
            {
                "key": k,
                "policy": p,
                "qsa": a.qsa(a.pf.LENGTHS[k], p),
                "launches": a.rows.launches("staged", 128),
            }
            for k in a.KEYS
            for p in a.POLICIES
        ]
        prior = {c["key"]: c for c in d["complete"]}
        d["complete"] = [
            prior[k] | {"policy": p, "qsa": a.qsa(a.pf.LENGTHS[k], p), "trial": t}
            for k in a.KEYS
            for t, seq in enumerate((a.POLICIES, a.POLICIES[::-1]))
            for p in seq
        ]
        r = a.trace(d, 3, self.anchor)
        s = a.rows.stage([r, r], a.KEYS, a.POLICIES)
        self.assertEqual(s["total"]["ratio"], 1)
        self.assertEqual(s["total"]["pairs"], 12)
        for x, y, k in (
            ("answer", a.KEYS[-1], "logits"),
            ("answer", a.KEYS[0], "output"),
            ("answer", a.KEYS[1], "cache"),
            ("complete", 1, "qsa"),
            ("complete", 4, "trial"),
            ("startup", 1, "qsa"),
            ("startup", 0, "qsa_prompt_tiles_requested"),
            ("comparisons", 4, "launches"),
            ("comparisons", 1, "qsa"),
            ("events", "cut", "exp_fused_long_up"),
        ):
            changed = copy.deepcopy(d)
            changed[x][y][k] = 2
            with self.subTest(field=k), self.assertRaises(ValueError):
                a.trace(changed, 3, self.anchor)


if __name__ == "__main__":
    unittest.main()
