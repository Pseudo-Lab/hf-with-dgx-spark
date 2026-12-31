"""Compare paired first-token observations and reject incomplete kernel counts."""

import copy
import unittest

import check_hf_head_http as a


class TestLayouts(unittest.TestCase):
    def test_order(self):
        self.assertEqual(a.policies(0), a.policies(7)[::-1])
        self.assertEqual(a.policies(3), a.policies(4)[::-1])
        self.assertEqual(a.options(3)[-1], "panels64")
        self.assertEqual(a.options(7)[-1], "rows64")
        for k in (1, -1, False, 4.0):
            with self.assertRaises(ValueError):
                a.policies(k)

    def test_launches(self):
        self.assertEqual(a.counts("grouped64")["attend_grouped"], 180)
        self.assertEqual(a.counts("rows64")["attend_pairs8"], 90)
        self.assertEqual(a.counts("panels64")["heads_panel_copies"], 80)
        self.assertEqual(a.counts("panels64")["prompt_heads_panels64"], 1440)
        self.assertNotIn("heads_panel_copies", a.counts("rows64"))
        self.assertEqual(a.counts("rows32")["prompt_heads"], 1440)

    def test_trace(self):
        keys = a.cold.sequence(0)
        prior = a.ev.read(a.pf.OUT / a.pf.filename(0))

        def http():
            def client(j, k):
                n = a.cold.depth(k)
                return {
                    "start": 4 * j + 1,
                    "chunks": [1],
                    "elapsed": 2,
                    "text": k,
                    "finish": "length",
                    "usage": {
                        "prompt_tokens": n,
                        "completion_tokens": 1,
                        "total_tokens": n + 1,
                    },
                }

            return {
                "wall": 100,
                "clients": [client(j, k) for j, k in enumerate(keys[::-1])],
                "ids": [[k, 1] for k in keys[::-1]],
            }

        control = {k: prior["events"]["32768-table"].copy() for k in keys}
        for k in keys:
            if a.cold.depth(k) == 8192:
                control[k].pop("extended_w3")
        parent = {
            "arm": "w3",
            "events": control,
            "prompt": {k: {"id": 1, "text": k} for k in keys},
        }
        d = parent | {
            "events": {},
            "tokenizer": a.cold.VOCAB,
            "selected": "panels64",
            "policy": [],
        }
        for p in a.POLICIES:
            e = copy.deepcopy(control)
            if p != "grouped64":
                for item in e.values():
                    for side in ("up", "down"):
                        item["w3_rows128_" + side] = item.pop("w3_fused_long_" + side)
            d["policy"].append(
                {
                    "name": p,
                    "launches": a.counts(p),
                    "probes": [{"tokens": n, "ns": 1} for n in a.cold.DEPTHS],
                    "events": e,
                    "proof": a.ev.fingerprint(parent | {"events": e}),
                    "http": http(),
                    "ticks": [[k, 1, 1] for k in keys],
                    "heads_ms": {k: [1.0] * 80 for k in keys},
                }
            )
        out = a.trace(d, 0, parent)
        for field in ("device", "http", "heads"):
            stats = a.timing([out, out], 32768, field)["panels64"]
            self.assertEqual(stats["rows32"]["ratio"], 1)
            self.assertEqual(stats["grouped64"]["wins"], 0)
            self.assertEqual(len(stats["rows32"]["paired"]), 6)
            if field == "heads":
                self.assertEqual(stats["median_ms"], 80)
                self.assertNotIn("median_tps", stats)
        for key in ("name", "heads_ms", "launches", "ticks", "proof"):
            sample = copy.deepcopy(d)
            arow = sample["policy"][-1]
            if key == "name":
                arow[key] = "rows64"
            elif key == "heads_ms":
                arow[key][keys[-1]].pop()
            elif key == "launches":
                arow[key]["heads_panel_copies"] += 1
            elif key == "ticks":
                arow[key][0][1] = 0
            else:
                arow[key] = "0" * 64
            with self.subTest(field=key), self.assertRaises(ValueError):
                a.trace(sample, 0, parent)


if __name__ == "__main__":
    unittest.main()
