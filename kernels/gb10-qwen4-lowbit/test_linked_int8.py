"""Enforce graph counts, accepted lengths, timing and proposal history offline."""

import unittest
from copy import deepcopy

import linked_int8_check as c


def example():
    gold = {k: {"tokens": 129} for k in c.CASES}
    d = {}
    prior = {"verified_cases": {}}
    for method in c.METHODS:
        short = method == "series16"
        event = {
            "history": ("1" if short else "2") * 64,
            "widths": {"16": [8, 128]} if short else {"128": [1, 128]},
            "periodic": 0 if short else 1,
        }
        records = {
            k: {"proof": c.ev.fingerprint(gold[k]), "events": deepcopy(event)}
            for k in c.CASES
        }
        d[method] = {"capture": c.calls(method), "events": records}
        prior["verified_cases"][method] = {"struct": deepcopy(event)}
    return d, gold, prior


class TestLinkedPanel(unittest.TestCase):
    def test_full_vocabulary(self):
        data, gold, prior = example()
        trial = {"mixed32": data["mixed32"], "vocab32": deepcopy(data["mixed32"])}
        trace = c.calls("vocab32")
        trial["vocab32"]["capture"] = trace
        self.assertEqual([v["vocab4_d32"] for v in trace.values()], [1, 2, 4])
        self.assertEqual(
            c.config(True)["order"], ["mixed32", "vocab32", "vocab32", "mixed32"]
        )
        self.assertEqual(
            c.replay(trial, gold, prior, vocab=True)["vocab32"]["series"]["panels"], 4
        )
        del trace["32"]["vocab4_d32"]
        with self.assertRaises(ValueError):
            c.replay(trial, gold, prior, vocab=True)

    def test_all_intermediate_checkpoints(self):
        data, gold, prior = example()
        methods = {k: dict(data["mixed32"], capture=c.calls(k)) for k in c.CARRY}
        self.assertEqual(c.config(carry=True)["order"], list(c.CARRY + c.CARRY[::-1]))
        quad = methods["carry_quad"]["capture"]
        self.assertEqual(quad["128"]["carry16"], 210)
        self.assertEqual(quad["128"]["z_panel_i8_quad_2048_128"], 30)
        self.assertNotIn("carry16", methods["quad"]["capture"]["128"])
        counts = methods["carry32"]["capture"]
        self.assertEqual([v["carry16"] for v in counts.values()], [30, 90, 210])
        self.assertEqual(
            c.replay(methods, gold, prior, carry=True)["carry32"]["struct"]["linked"], 1
        )
        with self.assertRaises(ValueError):
            c.config(layouts=True, carry=True)
        counts["64"]["carry16"] -= 1
        with self.assertRaises(ValueError):
            c.replay(methods, gold, prior, carry=True)

    def test_layouts(self):
        data, gold, prior = example()
        trials = {m: dict(data["mixed32"], capture=c.calls(m)) for m in c.LAYOUTS}
        self.assertEqual(
            c.replay(trials, gold, prior, layouts=True)["quad"]["csv"]["panels"], 4
        )
        self.assertEqual(
            c.config(layouts=True)["order"], list(c.LAYOUTS + c.LAYOUTS[::-1])
        )
        with self.assertRaises(ValueError):
            c.config(vocab=True, layouts=True)
        trials["quad"]["capture"]["128"] = trials["interleaved"]["capture"]["128"]
        with self.assertRaises(ValueError):
            c.replay(trials, gold, prior, layouts=True)

    def test_counts(self):
        self.assertEqual(sum(sum(v.values()) for v in c.calls("mixed32").values()), 560)
        self.assertEqual(c.calls("panel32")["128"]["z_panel_i8_2048_32"], 120)
        self.assertEqual(c.replay(*example())["panel32"]["csv"]["panels"], 4)
        for bad in ("graph", "legacy", "cycle", "history", "signed"):
            d, proof, prior = example()
            if bad == "graph":
                del d["panel32"]["capture"]["64"]
            elif bad == "legacy":
                d["series16"]["events"]["struct"]["events"]["widths"] = {
                    "128": [1, 128]
                }
            elif bad == "cycle":
                d["periodic128"]["events"]["series"]["events"]["periodic"] = 2
            elif bad == "history":
                d["mixed32"]["events"]["korean"]["events"]["history"] = "0" * 64
            else:
                prior["verified_cases"]["periodic128"]["struct"]["history"] = "3" * 64
            with self.subTest(change=bad), self.assertRaises(ValueError):
                c.replay(d, proof, prior)

    def test_timer(self):
        t = {"first_ns": 10**9, "last_ns": 2 * 10**9, "total_ns": 4 * 10**9}
        self.assertEqual(c.timing(t, 301)["decode_tps"], 100)
        with self.assertRaises(ValueError):
            c.timing(t | {"last_ns": t["total_ns"] + 1}, 50)

    def test_prompt(self):
        self.assertEqual(set(c.local.TEXTS), set(c.INPUTS))
        for k, v in c.INPUTS.items():
            self.assertEqual(v["text"], c.ev.fingerprint(c.local.TEXTS[k]))
            c.ev.sha(v["input"])


if __name__ == "__main__":
    unittest.main()
