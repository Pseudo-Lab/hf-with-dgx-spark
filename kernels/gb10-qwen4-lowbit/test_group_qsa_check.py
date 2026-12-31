"""Reject incomplete 32-way QSA measurements and changes in any cache field."""

import unittest
from copy import deepcopy

import group_qsa_check as c


class QSA(unittest.TestCase):
    def test_layout(self):
        d = {
            "append": [[i, 32] for i in range(3, 40, 4)],
            "kv": [[3 + 4 * (j // 2), 16] for j in range(20)],
            "capacity": 2048,
            "requests": 32,
        }
        c.layout(d, True)
        with self.assertRaises(ValueError):
            c.layout(d, False)
        for op in ("append", "kv"):
            wrong = deepcopy(d)
            wrong[op][1][0] = 0
            with self.assertRaises(ValueError):
                c.layout(wrong, True)

    def test_micro(self):
        d = {
            "inputs": "a" * 64,
            "cos": "b" * 64,
            "sin": "c" * 64,
            "positions": c.positions(640),
            "trials": [
                [
                    [name, 20000 if name == "parts" else 10000]
                    for name in c.ORDER[:: 1 if i % 2 == 0 else -1]
                ]
                for i in range(16)
            ],
            "proof": [{f: ["b" * 64, "b" * 64] for f in c.FIELDS} for _ in range(10)],
        }
        self.assertEqual(c.micro(d, 640)["layer_us"], [2, 1])
        self.assertEqual(c.micro(d, 640)["wins"], 8)
        with self.assertRaises(ValueError):
            c.micro(d, 384)
        for field in ("keys", "values", "groups", "tail", "output"):
            wrong = deepcopy(d)
            wrong["proof"][-1][field][0] = "1" * 64
            with self.assertRaises(ValueError):
                c.micro(wrong, 640)
        d["trials"][-1].reverse()
        with self.assertRaises(ValueError):
            c.micro(d, 640)


if __name__ == "__main__":
    unittest.main()
