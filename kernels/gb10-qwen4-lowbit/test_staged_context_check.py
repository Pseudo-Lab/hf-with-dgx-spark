"""Exercise the staged W3 context experiment without CUDA or weights."""

import unittest
from copy import deepcopy

import staged_context_check as c


def counts(mode, scale):
    prefix = "w3_staged_" if mode == "staged" else "w3_"
    return {
        "routed": 40 * scale,
        prefix + "long_up": 40 * scale,
        prefix + "long_down": 40 * scale,
    }


class Cases(unittest.TestCase):
    def setUp(self):
        self.stock = c.peer.audit(c.ev.read(c.peer.OUT / "tensorfold.json"))
        ref = {"tokens": 128, "output": "o", "eos": False, "cache": "slot"}
        self.proof = [ref] * 4
        keys = list(c.ctx.BANDS["short"])
        group = self.group = {"width": 4, "rounds": []}
        for k, mode in enumerate(c.ORDER):
            samples = []
            verified = []
            for i in keys:
                samples.append(
                    {
                        "index": i,
                        "width": 4,
                        "outputs": ["o"] * 4,
                        "caches": [c.ev.fingerprint("slot")] * 4,
                        "commits": ["1111"] * 127,
                        "tokens": 128,
                        "first_ns": 10 if mode == "current" else 5,
                        "total_ns": 20 if mode == "current" else 15,
                    }
                )
                verified.append(
                    {
                        "index": i,
                        "proof": [c.ev.fingerprint(ref)] * 4,
                        "calls": counts(mode, 2 if i < 3 else 4),
                    }
                )
            group["rounds"].append(
                {
                    "mode": mode,
                    "runs": samples if k < 2 else samples[::-1],
                    "verified": verified if k < 2 else None,
                }
            )

    def test_intervals(self):
        table = c.contrast(self.group, "short", 4, self.proof, self.stock)
        self.assertEqual(len(table), 4)
        self.assertEqual(table[0]["first_gain"], 2)
        self.assertAlmostEqual(table[0]["total_gain"], 4 / 3)
        for k, v in (
            ("outputs", ["x"] * 4),
            ("first_ns", 0),
            ("caches", []),
            ("index", 0),
            ("commits", ["2222"] + ["1111"] * 125),
        ):
            d = deepcopy(self.group)
            d["rounds"][2]["runs"][0][k] = v
            with self.assertRaises(ValueError):
                c.contrast(d, "short", 4, self.proof, self.stock)
        for k in ("calls", "proof"):
            d = deepcopy(self.group)
            d["rounds"][1]["verified"][0][k] = {}
            with self.assertRaises(ValueError):
                c.contrast(d, "short", 4, self.proof, self.stock)

    def test_limits(self):
        c.paths({"routed": 40}, 11, 1, "current")
        staged = counts("staged", 1)
        c.paths(staged, 7, 1, "staged")
        with self.assertRaises(ValueError):
            c.paths(staged, 8, 1, "staged")
        staged["extended_w3"] = 40
        c.paths(staged, 8, 1, "staged")
        with self.assertRaises(ValueError):
            c.paths(staged, 8, 1, "current")


if __name__ == "__main__":
    unittest.main()
