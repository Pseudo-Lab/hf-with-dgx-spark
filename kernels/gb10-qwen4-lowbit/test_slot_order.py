"""Detect changed slot assignments, drops, stale state or unexamined outputs."""

import unittest
from copy import deepcopy

import slot_order_check as c


def control():
    def value(k):
        n, h = c.REQUESTS[k]
        end = n + c.N - 1
        counts = {
            "conv": (32, 1056770),
            "recurrent": (30, 15728640),
            "length": (30, 30),
            "keys": (10, 5120 * end),
            "values": (10, 5120 * end),
            "groups": (10, 1280 * ((end + 3) // 4)),
            "tail": (10, 10240),
        }
        return {
            "tokens": c.N,
            "input": h,
            "shape": [c.N, c.ev.V],
            "output": h,
            "text": h,
            "logits": h,
            "scores": h,
            "watch": {str(i): {"token": h, "gap": 0.0, "logits": h} for i in c.WATCH},
            "eos": [7, 8, 319],
            "cache": {
                key: {"tensors": a, "elements": b, "sha256": h}
                for key, (a, b) in counts.items()
            },
        }

    return {k: value(k) for k in c.REQUESTS}


def generate(width):
    ref = control()
    rows = []
    for keys in c.orders(width):
        item = {"slots": list(keys), "proofs": [deepcopy(ref[k]) for k in keys]}
        if width == 4:
            item["commits"] = (
                ["8211"] * 39 + ["7211"] + ["0211"] * 119 + ["0111"] + ["0011"] * 159
            )
        else:
            item["steps"] = c.N
        rows.append(item)
    return rows, ref


class SlotOrder(unittest.TestCase):
    def test_profiles_collect_raw_logits(self):
        for profile in (c.DENSE, c.W3):
            settings = c.config(profile)["settings"]
            self.assertIs(settings["screen_head"], False)
            self.assertEqual(settings["screen_bits"], 5)
            self.assertFalse(settings.get("native_head", False))
        self.assertNotIn("settings", c.config(c.NATIVE))

    def test_schedule_keeps_quiet_slots_and_counts_last(self):
        for n in (2, 4):
            rows, ref = generate(n)
            summary = c.compare(rows, n, ref)
            self.assertEqual(summary["requests"], n * 4)
            self.assertEqual(summary["replays"], [319] * 4)
            if n == 4:
                self.assertEqual(
                    summary["paths"]["days"]["steps"],
                    [160, 319, 40, 319, 40, 319, 160, 319],
                )
                self.assertEqual(summary["paths"]["numbers"]["distinct"], 3)

    def test_late_mismatch(self):
        rows, ref = generate(4)
        for part in ("output", "text", "scores", "logits", "cache", "watch", "eos"):
            candidate = deepcopy(rows)
            x = candidate[-1]["proofs"][1]
            if part == "watch":
                x[part]["283"]["logits"] = "f" * 64
            elif part == "cache":
                x[part]["tail"]["sha256"] = "0" * 64
            elif part == "eos":
                x[part] = []
            else:
                x[part] = "1" * 64
            with self.subTest(part=part), self.assertRaises(ValueError):
                c.compare(candidate, 4, ref)

    def test_cannot_omit_or_relabel(self):
        rows, ref = generate(2)
        with self.assertRaises(ValueError):
            c.compare(rows[:-1], 2, ref)
        bad = deepcopy(rows)
        bad[2]["slots"].reverse()
        with self.assertRaises(ValueError):
            c.compare(bad, 2, ref)
        bad = deepcopy(rows)
        bad[0]["proofs"].reverse()
        with self.assertRaises(ValueError):
            c.compare(bad, 2, ref)
        rows[0]["steps"] -= 1
        with self.assertRaises(ValueError):
            c.compare(rows, 2, ref)

    def test_bad_replays(self):
        rows = generate(4)[0][0]["commits"]
        for variant in (
            rows[:-1],
            rows + ["0000"],
            ["0000"] + rows[1:],
            ["9211"] + rows[1:],
            rows[:40] + ["1211"] + rows[41:],
            ["999"],
        ):
            with self.assertRaises(ValueError):
                c.schedule(variant)

    def test_config(self):
        for profile in c.PROFILES:
            cfg = c.config(profile)
            self.assertFalse(cfg["mask_eos"])
            self.assertTrue(cfg["ignore_eos"])
            if profile != c.NATIVE:
                self.assertFalse(cfg["settings"]["screen_head"])
                self.assertEqual(cfg["depth"], 7)
        with self.assertRaises(ValueError):
            c.config("other")
        with self.assertRaises(ValueError):
            c.orders(3)


if __name__ == "__main__":
    unittest.main()
