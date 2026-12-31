import unittest
from copy import deepcopy

import staged_attention_check as c


class Ablation(unittest.TestCase):
    def setUp(self):
        self.stock = c.peer.audit(c.ev.read(c.peer.OUT / "tensorfold.json"))
        ref = {"tokens": 128, "output": "o", "eos": False, "cache": "slot"}
        keys = self.keys = (0, 4, 11)
        self.proof = [ref] * len(keys)
        self.history = {i: ([[1, 1, 0, 0]] * 126, 0) for i in keys}
        self.rows = []
        for k, mode in enumerate(c.ORDER):
            enabled = mode in c.STAGING
            samples = []
            verified = []
            for i in keys:
                long = c.peer.LENGTHS[i] > 8192
                prefix = "w3_staged_" if enabled else "w3_"
                hits = {"routed": 40}
                if long and enabled:
                    hits["extended_w3"] = 40
                if enabled or not long:
                    for op in ("up", "down"):
                        hits[prefix + "long_" + op] = 40
                samples.append(
                    {
                        "index": i,
                        "width": 1,
                        "output": "o",
                        "cache": c.ev.fingerprint("slot"),
                        "tokens": 128,
                        "events": self.history[i][0],
                        "series_blocks": 0,
                        "first_ns": 10 if mode == "current" else 5,
                        "last_ns": 12,
                        "total_ns": 20 if mode == "current" else 15,
                        "attention": c.expected(i, mode),
                    }
                )
                verified.append(
                    {
                        "index": i,
                        "proof": c.ev.fingerprint(ref),
                        "calls": hits,
                        "attention": c.expected(i, mode),
                    }
                )
            self.rows.append(
                {
                    "mode": mode,
                    "runs": samples if k < 4 else samples[::-1],
                    "verified": verified if k < 4 else None,
                }
            )

    def compare(self, rows):
        return c.compare(rows, self.keys, self.proof, self.stock, self.history)

    def test_ratios(self):
        out = self.compare(self.rows)
        self.assertEqual(len(out), 3)
        timings = c.durations(out)
        self.assertAlmostEqual(timings["current"]["first_s"], 3e-8)
        self.assertAlmostEqual(
            timings["combined"]["wall_tps"] / timings["current"]["wall_tps"], 4 / 3
        )
        for row in out:
            self.assertEqual(row["gains"][0]["first"], 2)
            self.assertAlmostEqual(row["gains"][0]["total"], 4 / 3)
            self.assertEqual(len(row["gains"][0]["pairs"]), 2)
        self.assertEqual(c.expected(0, "combined")["qsa"], {})
        self.assertEqual(c.expected(4, "combined")["qsa"], {"attend_sparse": 10})

    def test_gate(self):
        a = deepcopy(self.rows[1])
        b = deepcopy(a)
        b["mode"] = "gate"
        for v in b["verified"]:
            v["calls"] = {
                k.replace("w3_staged_", "w3_fused_"): n for k, n in v["calls"].items()
            }
            v["calls"]["w3_inverse"] = 40

        def end(mode):
            last = deepcopy(mode)
            last["verified"] = None
            last["runs"].reverse()
            return last

        rows = [a, b, end(b), end(a)]

        def gate(rows):
            return c.compare(
                rows, self.keys, self.proof, self.stock, self.history, gate=True
            )

        result = gate(rows)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[2]["gains"][0]["total"], 1)
        self.assertEqual(set(c.durations(result, gate=True)), set(c.GATED))
        for key, n in (
            ("w3_inverse", 39),
            ("w3_fused_long_up", 39),
            ("w3_staged_long_up", 40),
            ("extended_w3", 0),
        ):
            changed = deepcopy(rows)
            changed[1]["verified"][2]["calls"][key] = n
            with self.assertRaises(ValueError):
                gate(changed)

    def test_reject(self):
        for path, replacement in (
            ((0, "mode"), "combined"),
            ((1, "verified", 0, "attention", "fusion"), {}),
            ((1, "verified", 2, "calls", "extended_w3"), 0),
            ((2, "verified", 1, "proof"), "wrong"),
            ((5, "runs", 0, "attention", "qsa"), {}),
            ((7, "runs", 0, "index"), 0),
            ((7, "runs", 2, "output"), "new"),
            ((6, "runs", 0, "series_blocks"), 3),
            ((4, "runs", 1, "cache"), "other"),
        ):
            rows = deepcopy(self.rows)
            dst = rows
            for key in path[:-1]:
                dst = dst[key]
            dst[path[-1]] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.compare(rows)


if __name__ == "__main__":
    unittest.main()
