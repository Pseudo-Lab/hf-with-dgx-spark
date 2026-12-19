"""Check all served messages across two builds without storing any text."""

import unittest
from copy import deepcopy

import spark_fused_check as study
import spark_http_check as http


def example(latency):
    items = []
    for i in range(128):
        items.append(
            {
                "input": str(i),
                "text": "a" * 64,
                "decoded": "a" * 64,
                "usage": {
                    "prompt_tokens": 16,
                    "completion_tokens": 512,
                    "total_tokens": 528,
                },
                "finish": "length",
                "output": "b" * 64,
                "elapsed": latency * 10,
                "chunks": [latency, latency * 9],
            }
        )
    return {
        "references": ["1" * 64],
        "cache": "3" * 64,
        "traces": "4" * 64,
        "settings": {},
        "transport": {},
        "runs": [
            {"kind": "direct"},
            {"kind": "http", "clients": items[:64]},
            {"kind": "http", "clients": items[64:]},
            {"kind": "direct"},
        ],
    }


class NewGraph(unittest.TestCase):
    def test_outputs(self):
        base, new = example(2000000), example(1000000)
        result = study.compare(base, new)
        self.assertEqual(result["tokens"], 65536)
        self.assertEqual(result["first"]["ms"], [2, 1])
        self.assertEqual(result["elapsed"]["wins"], 128)
        for key in ("text", "input", "output", "decoded", "finish", "usage"):
            changed = deepcopy(new)
            changed["runs"][2]["clients"][-1][key] = None
            with self.assertRaises(ValueError):
                study.compare(base, changed)
        new["runs"][1]["clients"].pop()
        with self.assertRaises(ValueError):
            study.compare(base, new)

    def test_choice(self):
        self.assertIn("row_norm_run.py", http.sources(http.FUSED))
        self.assertNotIn("row_norm_run.py", http.sources("both"))
        with self.assertRaises(ValueError):
            http.sources("typo")
        v = http.study.wide32
        p = v.settings("p8-wide")
        t = v.preset.tile
        m = v.preset.state.panels
        policy = dict.fromkeys(("up", "down"), "v4")
        row = {
            "ple": [
                ["ple_independent_ids", 32, 1, 16, 6],
                ["ple_independent_filter", 1024, 1, 256, 7],
            ],
            "residual": [["residual_decode", 128, 1, 128, 6]] * 79,
            "setup_ns": 1,
            "profile": p,
            "extra_bytes": 4 + 7 * 32 * 30 * 32 * 260 * 4,
            "vocab_grid": [["vocab4_d32", 320, 97, 32]],
            "delta_grid": {"batch_delta16_v8": 120},
            "calls": m.names(t.layout(policy), True, mixed=True),
            "attention_grid": m.launches(True, mixed=True),
            "expert_grid": t.launches(policy),
            "gather_grid": [["gather_tile_vectors_live", 256, 1, 32, 5]] * 40,
        }
        http.fused_graph(row)
        for k in ("ple", "residual", "attention_grid", "expert_grid", "gather_grid"):
            with self.assertRaises(ValueError):
                http.fused_graph(row | {k: row[k][1:]})


if __name__ == "__main__":
    unittest.main()
