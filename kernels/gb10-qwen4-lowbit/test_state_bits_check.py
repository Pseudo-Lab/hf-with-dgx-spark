"""Reject incomplete writes, stale states and timings from a different graph."""

import unittest
from copy import deepcopy

import state_bits_check as c


class StateBits(unittest.TestCase):
    def test_volume(self):
        self.assertEqual(c.GROUPS, 1966080)
        self.assertEqual(c.COMMITS, 63)
        raw = [c.GROUPS] * 63
        v = c.volume(raw)
        self.assertEqual(v["vector_bytes"], 1155614638080)
        self.assertEqual(v["tag_bytes"], 566 * c.GROUPS)
        self.assertEqual(v["fraction"], 0)
        self.assertEqual(v["packed_bytes"], v["vector_bytes"] + v["tag_bytes"])
        raw[0] -= 1
        self.assertEqual(c.volume(raw)["packed_bytes"], v["packed_bytes"] - 9 * 128)
        raw[-1] -= 1
        self.assertEqual(c.volume(raw)["packed_bytes"], v["packed_bytes"] - 17 * 128)
        for bad in (raw[1:], [False] * 63, [-1] * 63, [c.GROUPS + 1] * 63):
            with self.assertRaises(ValueError):
                c.volume(bad)

    def test_micro(self):
        ref = c.ev.read(c.period.OUTPUT.parent / "state-horizon/result.json")["groups"][
            0
        ]
        panel = {
            key: deepcopy(ref[key])
            for key in ("inputs", "positions", "counts", "reference")
        }
        panel["checks"] = {
            k: {
                "calls": {f"batch_delta16_{name}": 288},
                "extra_bytes": 4 + 7 * 6 * 2 * 32 * 260 * 4,
                "observed": ref["reference"].copy(),
                "matches": 16,
            }
            for k, name in zip(c.ORDER, ("v8", "e8"), strict=True)
        }
        panel["trials"] = [
            [
                [tag, 288000 * (1 if tag == "packed" else 2)]
                for tag in c.ORDER[:: 1 if i % 2 == 0 else -1]
            ]
            for i in range(16)
        ]
        self.assertEqual(c.micro(panel, ref, 2)["us"], [2, 1])
        self.assertEqual(c.micro(panel, ref, 2)["wins"], 8)
        for path, value in (
            (("checks", "packed", "observed", "state"), "a" * 64),
            (("checks", "vector", "observed", "bf16"), "b" * 64),
            (("inputs", "qkv"), "c" * 64),
            (("trials", 1, 1, 0), "packed"),
            (("trials", 0, 0, 1), 0),
            (("checks", "packed", "calls"), {"batch_delta16_v8": 288}),
            (("checks", "packed", "matches"), 15),
        ):
            copy = deepcopy(panel)
            parent = copy
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            with self.assertRaises(ValueError):
                c.micro(copy, ref, 2)


if __name__ == "__main__":
    unittest.main()
