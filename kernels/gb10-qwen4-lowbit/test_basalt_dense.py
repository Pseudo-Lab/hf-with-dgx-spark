"""Check all BF16 clocks and failure boundaries without loading weights."""

import unittest
from copy import deepcopy

import basalt_dense_check as c


class DenseTests(unittest.TestCase):
    def test_unscreened(self):
        cfg = c.policy()["settings"]
        self.assertIs(cfg["screen_head"], False)
        self.assertNotIn("screen_bits", cfg)
        self.assertFalse(cfg.get("native_head"))

    def setUp(self):
        self.gold = {
            k: {"tokens": 10, "output": "a", "logits": "b", "cache": "c"}
            for k in c.CASES
        }
        self.ref = {"proof": self.gold}

    def sample(self, phase):
        modes = c.speed.MTP if phase == "mtp" else (phase,)
        d = {"checked": {name: {} for name in modes}, "runs": []}
        for name, k in c.order(phase):
            h = c.ev.fingerprint([])
            stat = (
                {"scores": "b"}
                if phase == "reference"
                else {
                    "history": h,
                    "periodic": 0,
                    "widths": {"3": [3, 9]} if phase == "mtp" else {},
                }
            )
            d["checked"][name][k] = {"proof": c.ev.fingerprint(self.gold[k]), **stat}
            d["runs"].append(
                {
                    "case": k,
                    "mode": name,
                    "cache": c.ev.fingerprint("c"),
                    "output": "a",
                    "first_ns": 10,
                    "last_ns": 89,
                    "total_ns": 100,
                    **stat,
                }
            )
        return d

    def test_cases(self):
        self.assertFalse(c.policy()["settings"]["screen_head"])
        self.assertEqual(len(c.order("mtp")), 27)
        for phase in c.PHASES:
            d = self.sample(phase)
            rates = c.timings(d, self.ref, phase)
            for group in rates.values():
                self.assertEqual(len(group), 3)
                for x in group.values():
                    self.assertEqual(x["decode_tps"]["median"], 1e8)
                    self.assertEqual(
                        len(x["wall_tps"]["all"]), 3 if phase == "mtp" else 1
                    )

    def test_reject(self):
        ref = self.sample("reference")
        ref["checked"]["reference"]["struct"]["scores"] = "c"
        with self.assertRaises(ValueError):
            c.timings(ref, self.ref, "reference")
        for key, value in (
            ("cache", "wrong"),
            ("output", "wrong"),
            ("total_ns", 60),
            ("mode", "reference"),
            ("history", "changed"),
            ("periodic", 1),
        ):
            src = self.sample("mtp")
            d = deepcopy(src)
            d["runs"][-1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.timings(d, self.ref, "mtp")
        d = self.sample("scalar")
        d["runs"].pop()
        with self.assertRaises(ValueError):
            c.timings(d, self.ref, "scalar")


if __name__ == "__main__":
    unittest.main()
