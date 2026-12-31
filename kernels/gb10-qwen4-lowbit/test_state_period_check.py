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

    def test_extended(self):
        n = 8
        d = self.row(n)
        steps, params = probe.series(True)
        self.assertEqual(steps, 48)
        self.assertEqual(
            list(params.values()), [(i, 16) for i in (1, 2, 3, 4, 6, 8, 12, 16)]
        )
        keys = [probe.BASE, *params]
        order = probe.order(keys)
        d.update(
            order=order,
            ns=[100 if x == probe.BASE else 90 for x in order],
            counts=probe.counts(n, 48),
            checks={},
        )
        for k in keys:
            period, warps = params.get(k, (1, None))
            cap = 4 if period <= 4 else 8 if period <= 8 else 16
            suffix = "" if cap == 4 else f"_l{cap}"
            d["checks"][k] = {
                "observed": dict(d["reference"]),
                "commits": 48 // period,
                "matches": 18,
                "calls": {} if not warps else {"batch_delta16" + suffix: 288},
                "extra_bytes": 0 if not warps else 4 + (cap - 1) * 6 * n * 32 * 260 * 4,
            }
        out = probe.sweep(d, n, extended=True)
        self.assertEqual(out["p16w16"]["faster"], 18)
        self.assertEqual(out["p6w16"]["state_writes"], 8)
        with self.assertRaises(ValueError):
            probe.sweep(d, n)
        d["checks"]["p12w16"]["extra_bytes"] = 4 + 7 * 6 * n * 32 * 260 * 4
        with self.assertRaises(ValueError):
            probe.sweep(d, n, extended=True)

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
