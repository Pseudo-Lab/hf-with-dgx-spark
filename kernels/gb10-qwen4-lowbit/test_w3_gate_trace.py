"""Exercise the gate clock pairing and all shape, order and identity constraints."""

import copy
import hashlib
import unittest
from collections import Counter

import w3_gate_trace_check as c


class Gates(unittest.TestCase):
    def setUp(self):
        self.raw = bytearray()
        self.data = {}
        self.events = {}
        index = 0
        for key in c.prior.CASES:
            self.events[key] = {"widths": {str(n): [1, n] for n in c.WIDTHS}}
            self.data[key] = []
            for n in c.WIDTHS:
                row = bytes(range(n * 8)) * c.LAYERS
                self.raw.extend(row)
                plan = c.order(index)
                self.data[key].append(
                    {
                        "width": n,
                        "entries": n * 8 * c.LAYERS,
                        "activation": f"{index:064x}",
                        "mid": "b" * 64,
                        "down": "d" * 64,
                        "matched": list(c.MODES),
                        "order": plan,
                        "routes": hashlib.sha256(row).hexdigest(),
                        "ms": [
                            (4.0 if m == "serial2" else 7.0) + i % 2 * 2
                            for i, m in enumerate(plan)
                        ],
                    }
                )
                index += 1

    def test_costs(self):
        rows = c.parse(self.data, self.raw, self.events)
        result = c.summarize(rows)
        self.assertEqual(result["all"]["blocks"], 14)
        self.assertEqual(result["all"]["rows"], 70)
        self.assertEqual(result["bf16_per_mode"]["down"], 70 * 8 * 40 * 2048)
        self.assertEqual(result["observed_best"]["speed"], 8 / 5)
        self.assertEqual(result["all"]["comparisons"]["serial2"]["wins"], 14)
        self.assertEqual(result["all"]["fastest"], "serial2")
        self.assertEqual(result["widths"]["3"]["ms"]["split"], 16)
        self.assertEqual(
            Counter(c.order(i)[0] for i in range(20)),
            Counter(dict.fromkeys(c.MODES, 2)),
        )
        self.assertEqual(c.expected("shared2")["w3_narrow_gate_shared"], 40)

    def test_mutations(self):
        for name, value in {
            "width": True,
            "entries": 1,
            "activation": "x" * 64,
            "mid": "1" * 63,
            "down": "0",
            "matched": list(c.MODES)[1:],
            "order": c.order(1),
            "routes": "b" * 64,
            "ms": [0.0] * 20,
        }.items():
            data = copy.deepcopy(self.data)
            data["conv"][0][name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                c.parse(data, self.raw, self.events)
        with self.assertRaisesRegex(ValueError, "suffix"):
            c.parse(self.data, self.raw + b"x", self.events)
        with self.assertRaisesRegex(ValueError, "routes"):
            c.parse(self.data, self.raw[:-1], self.events)
        self.raw[0] = self.raw[1]
        self.data["conv"][0]["routes"] = hashlib.sha256(
            self.raw[: 2 * 8 * c.LAYERS]
        ).hexdigest()
        with self.assertRaisesRegex(ValueError, "Duplicate expert"):
            c.parse(self.data, self.raw, self.events)


if __name__ == "__main__":
    unittest.main()
