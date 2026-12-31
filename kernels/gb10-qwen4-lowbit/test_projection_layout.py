"""Independent add tree and tamper tests for BF16 address controls."""

import struct
import unittest

import projection_layout as plan
import projection_layout_check as check


def reduce32(columns, lanes):
    values = [0.0] * lanes

    def add(x, y):
        return struct.unpack("<f", struct.pack("<f", x + y))[0]

    for j, x in sorted(zip(columns, (2.0**26, -(2.0**26), 1.0), strict=True)):
        values[j % lanes] = add(values[j % lanes], x)
    while len(values) > 1:
        h = len(values) // 2
        values = [add(a, b) for a, b in zip(values[:h], values[h:], strict=True)]
    return values[0]


class TestLayout(unittest.TestCase):
    def test_rounding(self):
        for _, cols in plan.triples():
            for lanes in (16, 32):
                for t in cols[:256]:
                    self.assertEqual(plan.order(t, lanes), reduce32(t, lanes))
        self.assertEqual([plan.order((0, 16, 32), l) for l in (16, 32)], [1, 0])

    def test_bytes(self):
        bits = [1, 0, 1, 1, 1, 1, 1, 0]
        self.assertEqual(plan.packed(bits), "7d")
        self.assertEqual(check.unpack("7d", 8), bits)
        for case in ("ff00", "xx", "f", "AA"):
            with self.assertRaises(ValueError):
                check.unpack(case, 8)
        for bad in (bits[:-1], [2] * 8):
            with self.assertRaises(ValueError):
                plan.packed(bad)

    def test_mutation(self):
        old = {}
        data = {"records": {}}
        for (m, _), cols in plan.triples():
            seq = {}
            rows = []
            ref = [plan.order(t, 16) for t in cols]
            for w in plan.OFFSETS:
                for a in plan.OFFSETS:
                    vals = (
                        [plan.order(t, 32) for t in cols]
                        if w == 0 and m == 2048 and a % 2
                        else ref
                    )
                    key = plan.words(vals)
                    if w == 0:
                        old[m, a] = (
                            sum(vals),
                            key,
                            sum(x != y for x, y in zip(vals, ref, strict=True)),
                        )
                    if key not in seq:
                        seq[key] = plan.packed(vals)
                    rows.append([w, a, key, [0] * 10])
            data["records"][str(m)] = {"sequences": seq, "rows": rows}
        self.assertEqual(check.audit(data, old)["2048"]["different"], 4)
        first = data["records"]["2048"]["rows"][0]
        first[3][1] = 1
        with self.assertRaises(ValueError):
            check.audit(data, old)
        first[3][1] = 0
        first[2] = old[2048, 1][1]
        with self.assertRaises(ValueError):
            check.audit(data, old)


if __name__ == "__main__":
    unittest.main()
