"""Offline tests for the three-way DeltaNet comparison."""

import unittest
from copy import deepcopy

import check_hf_panels as b


def worker(i):
    pf = b.pf
    keys = pf.order(i)
    d = {
        "index": i,
        "mode": pf.config(i)[0],
        "events": {},
        "answer": {},
        "prompt": {},
        "decay": [],
    }
    for k in keys:
        d["prompt"][k] = {"id": 123}
        if k in pf.ANSWERS:
            d["answer"][k] = {"tokens": 4, "output": "example", "cache": [7]}
    for name in b.policies(i):
        ns = {"external": 12, "inline": 7, "panels": 5}[name]
        calls = [{"key": k, "ns": ns, "id": 123} for k in keys + keys[::-1]]
        complete = [
            {
                "key": k,
                "first_ns": ns,
                "last_ns": ns + 1,
                "total_ns": ns + 3,
                "output": "example",
                "cache": b.ev.fingerprint([7]),
            }
            for k in keys
            if k in pf.ANSWERS
        ]
        entry = {"policy": name, "proof": b.proof(d), "launches": b.launches(i, name)}
        (d if name == "external" else entry).update(calls=calls, complete=complete)
        d["decay"].append(entry)
    return d


class TestPanels(unittest.TestCase):
    def test_balance(self):
        for i in b.INDICES:
            self.assertEqual(b.policies(i), b.policies(7 - i)[::-1])
            n = 1110 if i in (0, 7) else 1080
            self.assertEqual(b.launches(i, "panels"), {"fused_delta_panels": n})
        self.assertRaises(ValueError, b.policies, 2)

    def test_controls(self):
        bundle = worker(3)
        b.variants(bundle)
        for path, bad in [
            (("decay", 1, "proof"), "x"),
            (("decay", 2, "launches"), {"fused_delta_inline": 1080}),
            (("decay", 2, "launches"), {"fused_delta_panels": 1079}),
            (("decay", 1, "calls", 0, "ns"), True),
            (("decay", 1, "calls", 2, "id"), 333),
            (("decay", 2, "complete", 1, "cache"), "x"),
            (("calls", 2, "key"), "missing"),
            (("events",), {"prompt": 1}),
            (("decay", 2, "policy"), "external"),
            (("decay", 0, "calls"), []),
        ]:
            d = deepcopy(bundle)
            row = d
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, b.variants, d)

    def test_stats(self):
        rows = list(map(worker, b.INDICES))
        for group in b.aggregate(rows).values():
            self.assertEqual(group["suite"]["external"]["answer_tokens"], 24)
            self.assertEqual(group["suite"]["inline"]["first_ms"], [56e-6, 56e-6])
            self.assertEqual(group["cases"]["pp1"]["panels"]["median_ms"], 5e-6)
            self.assertEqual(group["suite"]["panels"]["complete_s"], [48e-9, 48e-9])
        self.assertRaises(ValueError, b.aggregate, rows[:3])
        rows[1]["answer"]["4096-table"]["tokens"] = 7
        for row in rows[1]["decay"]:
            row["proof"] = b.proof(rows[1])
        self.assertRaises(ValueError, b.aggregate, rows)


if __name__ == "__main__":
    unittest.main()
