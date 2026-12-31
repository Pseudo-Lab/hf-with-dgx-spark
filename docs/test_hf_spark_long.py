"""Verify CLI and whole-answer checks before launching the long prompt suite."""

import copy
import unittest

import check_hf_spark_long as a


class TestPreset(unittest.TestCase):
    def test_config(self):
        self.assertEqual(a.configuration(0)[-1], ["--spark-long", "w3"])
        self.assertEqual(
            a.configuration(4)[-1],
            ["--spark-long", "bf16", "--prompt-head-tiles", "panels64"],
        )
        self.assertEqual([a.pf.LENGTHS[k] for k in a.KEYS], [2045, 4093, 8195, 32257])
        self.assertEqual(a.mixer(a.KEYS[0], 3), {"prompt_mix64": 81})
        self.assertEqual(a.mixer(a.KEYS[2], 7)["heads_panel_copies"], 80)
        self.assertNotIn("heads_panel_copies", a.mixer(a.KEYS[3], 7))
        with self.assertRaises(ValueError):
            a.layout(False)

    def test_fingerprint(self):
        ids = [i + 1 for i in range(a.LIMIT)]
        fields = {
            "prompt_ids": True,
            "prompt_tokens": 2045,
            "eos": False,
            "prompt_rows_requested": 128,
            "prompt_rows_layers": 0,
            "qsa_prompt_tiles_requested": "values8",
            "delta_head_order_requested": True,
            "delta_panels_requested": True,
            "prefill_dispatch": {},
        }
        row = a.extract(fields | {"generated_ids": ids}, a.KEYS[0])
        self.assertEqual(row["first"], 1)
        self.assertEqual(row["output"], a.ev.fingerprint(ids))
        self.assertNotIn("generated_ids", row)
        for seq in (ids[:-1], ids[1:] + [-1], ids[1:] + [True], ids[1:] + [a.ev.V]):
            with self.assertRaises(ValueError):
                a.extract(fields | {"generated_ids": seq}, a.KEYS[0])

    def test_complete(self):
        i = 4
        b = a.ev.read(a.pf.OUT / a.pf.filename(i))
        d = copy.deepcopy(b)
        d["inputs"] = {k: b["prompt"][k]["input"] for k in a.pf.ANSWERS}
        d["requests"] = []
        for k in a.KEYS:
            n = a.pf.LENGTHS[k]
            qsa = a.answers.qsa(n, "values8")
            dispatch = {
                "mixer": a.mixer(k, i),
                "qsa": qsa,
                "scan": {"delta_scan_heads": 30},
                "fusion": {"fused_delta_panels": 30},
            }
            d["requests"].append(
                {
                    "prompt_ids": True,
                    "prompt_tokens": n,
                    "eos": False,
                    "prompt_rows_requested": 128,
                    "prompt_rows_layers": 40 if n >= 8192 else 0,
                    "qsa_prompt_tiles_requested": "values8",
                    "delta_head_order_requested": True,
                    "delta_panels_requested": True,
                    "prefill_dispatch": dispatch,
                    "layout": a.layout(i),
                    "first": b["prompt"][k]["id"],
                    "tokens": a.LIMIT,
                    "output": b["answer"][k]["output"],
                    "key": k,
                }
            )
        d["cli"]["prefill_dispatch"] = d["requests"][0]["prefill_dispatch"]
        proof = a.trace(d, i, b)
        self.assertEqual(proof["tokens"], 2560)
        self.assertEqual(proof["cli_tokens"], 2048)
        self.assertEqual(proof["logits"], 2560 * a.ev.V)
        for field in (
            "output",
            "first",
            "layout",
            "prompt_tokens",
            "prompt_rows_layers",
            "qsa_prompt_tiles_requested",
            "delta_panels_requested",
        ):
            bad = copy.deepcopy(d)
            bad["requests"][-1][field] = -1
            with self.subTest(field=field), self.assertRaises(ValueError):
                a.trace(bad, i, b)
        bad = copy.deepcopy(d)
        bad["requests"][2]["prefill_dispatch"]["qsa"] = {"attend_bands": 10}
        with self.assertRaises(ValueError):
            a.trace(bad, i, b)
        bad = copy.deepcopy(d)
        bad["answer"]["4096-explain"]["logits"] = "0" * 64
        with self.assertRaises(ValueError):
            a.trace(bad, i, b)


if __name__ == "__main__":
    unittest.main()
