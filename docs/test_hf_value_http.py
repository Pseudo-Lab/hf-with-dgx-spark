"""Check HTTP order, paired device clocks and effective CUDA Rust dispatch."""

import copy
import unittest

import check_hf_value_http as a


class TestFirst(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(a.counts("values8")["attend_pairs8"], 120)
        self.assertEqual(a.counts("auto")["attend_bands"], 120)
        self.assertNotIn("attend_bands", a.counts("values8"))
        self.assertEqual(a.counts("auto")["delta_scan_heads"], 720)
        with self.assertRaises(ValueError):
            a.counts("bands")

    def test_timings(self):
        def worker(j):
            return {
                "clocks": {
                    p: {
                        edge: [
                            {k: 10**6 * (65 + j) * scale for k in a.cold.INPUTS}
                            for _ in range(r)
                        ]
                        for edge, r in (("device", 1), ("http", 2))
                    }
                    for p, scale in zip(a.POLICIES, (2, 1), strict=True)
                }
            }

        group = [worker(0), worker(1)]
        for n in a.cold.DEPTHS:
            for edge, size in (("device", 6), ("http", 12)):
                r = a.timing(group, n, edge)
                self.assertEqual(r["wins"], size)
                self.assertEqual(r["ratio"], 2)
                self.assertEqual(r["values8"]["process_ms"], [65, 66])
                self.assertAlmostEqual(
                    r["values8"]["median_tps"], n * 500 * (1 / 65 + 1 / 66)
                )
                self.assertEqual(r["paired"], [2] * size)
                with self.assertRaises(ValueError):
                    a.timing(group[:1], n, edge)

    def test_trace(self):
        order = a.cold.sequence(0)

        def clock(keys):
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
                "clients": [client(j, k) for j, k in enumerate(keys)],
                "ids": [[k, 1] for k in keys],
            }

        prior = a.ev.read(a.pf.OUT / a.pf.filename(0))
        normal = prior["events"]["32768-table"]
        wide = normal.copy()
        for side in ("up", "down"):
            wide["w3_rows128_" + side] = wide.pop("w3_fused_long_" + side)
        anchor = {
            "arm": "w3",
            "prompt": {k: {"id": 1, "text": k} for k in order},
            "events": {k: normal.copy() for k in order},
        }
        d = anchor | {"events": {k: wide.copy() for k in order}}
        for k in order:
            if a.cold.depth(k) == 8192:
                anchor["events"][k].pop("extended_w3")
                d["events"][k].pop("extended_w3")
        proof = a.ev.fingerprint(d)
        d.update(
            tokenizer=a.cold.VOCAB,
            policy=[
                {
                    "policy": p,
                    "proof": proof,
                    "launches": a.counts(p),
                    "probes": [{"tokens": n, "ns": 1} for n in a.cold.DEPTHS],
                    "ticks": [[k, 1, 1] for k in order],
                    "http": [clock(order[::-1]), clock(order)],
                }
                for p in a.POLICIES
            ],
        )
        self.assertEqual(a.trace(d, 0, anchor)["proof"], proof)
        for field in ("order", "clock", "output", "kernel", "expert"):
            sample = copy.deepcopy(d)
            row = sample["policy"][1]
            if field == "order":
                row["http"].reverse()
            elif field == "clock":
                row["ticks"][1][2] = 0
            elif field == "output":
                row["http"][1]["ids"][0][1] = 0
            elif field == "kernel":
                row["launches"] = a.counts("auto")
            else:
                sample["events"][order[-1]]["w3_rows128_down"] -= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                a.trace(sample, 0, anchor)


if __name__ == "__main__":
    unittest.main()
