import unittest
from copy import deepcopy

import adaptive_window_check as c


class Ablation(unittest.TestCase):
    def setUp(self):
        ref = {"tokens": 128, "output": "o", "eos": False, "cache": "slot"}
        keys = self.keys = (0, 4, 11)
        self.proof = [ref] * len(keys)
        self.history = {i: ([[1, 1, 0, 0]] * 126, 0) for i in keys}
        self.rows = []
        for k, mode in enumerate(c.ORDER):
            enabled = True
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
                        "first_ns": 10 if mode == "triton" else 5,
                        "last_ns": 12,
                        "total_ns": 20 if mode == "triton" else 15,
                        "attention": c.attention.expected(i, "combined"),
                    }
                )
                verified.append(
                    {
                        "index": i,
                        "proof": c.ev.fingerprint(ref),
                        "calls": hits,
                        "attention": c.attention.expected(i, "combined"),
                    }
                )
            self.rows.append(
                {
                    "mode": mode,
                    "runs": samples if k < 4 else samples[::-1],
                    "verified": verified,
                    "capture": c.capture(mode),
                    "factor_bytes": 31948800 * bool(c.LIMITS[mode]),
                }
            )

    def compare(self, rows):
        return c.compare(rows, self.keys, self.proof, self.history)

    def test_inline(self):
        rows = deepcopy(self.rows)
        for row, name in zip(
            rows, c.policy("short", inline=True)["order"], strict=True
        ):
            row.update(mode=name, capture=c.capture(name), factor_bytes=31948800)
            for case in row["verified"] + row["runs"]:
                case["attention"] = c.expected(case["index"], name)
                if "calls" in case:
                    case["calls"] = {
                        k.replace("w3_staged_", "w3_fused_"): v
                        for k, v in case["calls"].items()
                    } | {"w3_inverse": 40}

        def run():
            return c.compare(rows, self.keys, self.proof, self.history, inline=True)

        result = run()
        self.assertEqual(len(result[0]["gains"]), 5)
        self.assertEqual(tuple(c.durations(result, inline=True)), c.FACTORIAL)
        with self.assertRaises(ValueError):
            c.policy("short", mixer=True, inline=True)
        for index, group, key, value in (
            (1, "verified", "fusion", {"fused_delta_prepare": 30}),
            (2, "runs", "mixer", {}),
            (3, "verified", "fusion", {"fused_delta_inline": 30}),
            (0, "runs", "mixer", {"prompt_mix64": 81}),
        ):
            observed = rows[index][group][0]["attention"]
            old = observed[key]
            observed[key] = value
            with self.assertRaises(ValueError):
                run()
            observed[key] = old

    def test_ratios(self):
        out = self.compare(self.rows)
        self.assertEqual(len(out), 3)
        timings = c.durations(out)
        self.assertAlmostEqual(timings["triton"]["first_s"], 3e-8)
        self.assertAlmostEqual(
            timings["rust"]["wall_tps"] / timings["triton"]["wall_tps"], 4 / 3
        )
        for row in out:
            self.assertEqual(row["gains"][0]["first"], 2)
            self.assertAlmostEqual(row["gains"][0]["total"], 4 / 3)
            self.assertEqual(len(row["gains"][0]["pairs"]), 2)
        self.assertEqual(c.attention.expected(0, "combined")["qsa"], {})
        self.assertEqual(
            c.attention.expected(4, "combined")["qsa"], {"attend_sparse": 10}
        )

        self.assertAlmostEqual(out[0]["times"]["triton"]["return_tps"], 127 * 1e8)
        self.assertAlmostEqual(out[0]["times"]["rust"]["after_s"], 1e-8)

    def test_mixer(self):
        arms = []
        for j, name in enumerate((*c.MIXED, *c.MIXED[::-1])):
            arm = deepcopy(self.rows[1 if j < 2 else -2])
            arm["mode"] = name
            for row in arm["verified"]:
                row["calls"] = {
                    k.replace("_staged_", "_fused_"): v for k, v in row["calls"].items()
                } | {"w3_inverse": 40}
                row["attention"] = c.expected(row["index"], name)
            for row in arm["runs"]:
                row["attention"] = c.expected(row["index"], name)
            arms.append(arm)

        def compare(rows):
            return c.compare(rows, self.keys, self.proof, self.history, mixer=True)

        out = compare(arms)
        self.assertEqual(set(c.durations(out, mixer=True)), set(c.MIXED))
        self.assertEqual(arms[2]["runs"][0]["attention"]["mixer"], {"prompt_mix32": 81})
        for key in ("verified", "runs"):
            broken = deepcopy(arms)
            broken[1][key][0]["attention"]["mixer"]["prompt_mix64"] = 80
            with self.assertRaises(ValueError):
                compare(broken)
        broken = deepcopy(arms)
        broken[1]["verified"][0]["calls"]["w3_inverse"] = 39
        with self.assertRaises(ValueError):
            compare(broken)
        with self.assertRaises(ValueError):
            self.compare(arms)

    def test_events(self):
        events = [
            [7, 7, 3, 0],
            [5, 5, 2, 0],
            [7, 7, 7, 0],
            [15, 15, 15, 14],
            [1, 1, 0, 0],
        ]
        a = c.ledger(events, 16)
        b = c.ledger(events, 12)
        self.assertEqual(a["accepted"], 32)
        self.assertEqual(a["writes"], 3)
        self.assertEqual(b["writes"], 4)
        self.assertEqual(a["tail"], 1)
        self.assertEqual(a["widths"]["8"], [2, 12])
        self.assertEqual(a["replayed"], 4 + 7 + 15 + 16 + 1)
        for k, n in ((0, 0), (8, 1), (15, 16), (3, 4)):
            with self.assertRaises(ValueError):
                c.ledger([[k, k, n, 0]], 16)

    def test_reject(self):
        for path, replacement in (
            ((0, "mode"), "rust"),
            ((1, "capture", "defer_flex"), 630),
            ((3, "factor_bytes"), 0),
            ((2, "capture", "verify16"), 0),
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
