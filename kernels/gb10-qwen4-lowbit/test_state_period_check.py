import unittest
from copy import deepcopy

import state_period_check as probe


class TestSweep(unittest.TestCase):
    def row(self, n):
        target = {"bf16": "0" * 64, "state": "1" * 64}
        checks = {}
        for label in probe.KEYS:
            p, w = probe.PARAMS.get(label, (1, None))
            checks[label] = {
                "observed": dict(target),
                "calls": {} if w is None else {f"batch_delta{w}": 72},
                "commits": 12 // p,
                "extra_bytes": 0 if w is None else 4 + 3 * 6 * n * 32 * 260 * 4,
                "matches": 26,
            }
        return {
            "positions": n,
            "checks": checks,
            "reference": target,
            "counts": probe.counts(n),
            "order": probe.order(),
            "ns": [100 if k == probe.BASE else 90 for k in probe.order()],
            "inputs": dict.fromkeys(
                ("qkv", "ab", "initial", "lookup", "codes", "sigmoid"), "2" * 64
            ),
        }

    def test_balance(self):
        size = len(probe.KEYS)
        order = probe.order()
        self.assertEqual(len(order), 2 * size * size)
        for i in range(size):
            self.assertEqual(sorted(order[i::size]), sorted(probe.KEYS * 2))
        data = self.row(8)
        out = probe.sweep(data, 8)
        self.assertEqual(out["p3w8"]["faster"], 26)
        self.assertEqual(probe.select({"8": out}), "p1w4")
        data["ns"] = [70 if k == "p4w16" else 100 for k in order]
        self.assertEqual(probe.select({"8": probe.sweep(data, 8)}), "p4w16")

    def test_reject_stale_state(self):
        d = self.row(2)
        for field, val in (
            ("observed", {"bf16": "0" * 64, "state": "3" * 64}),
            ("matches", 25),
            ("commits", 5),
            ("extra_bytes", 4),
            ("calls", {}),
        ):
            row = deepcopy(d)
            row["checks"]["p3w8"][field] = val
            with self.assertRaises(ValueError):
                probe.sweep(row, 2)
        with self.assertRaises(ValueError):
            probe.sweep(d | {"ns": [True] * len(probe.order())}, 2)
        with self.assertRaises(ValueError):
            probe.sweep(d | {"order": list(reversed(probe.KEYS))}, 2)
        with self.assertRaises(ValueError):
            probe.sweep(d, 8)


if __name__ == "__main__":
    unittest.main()
