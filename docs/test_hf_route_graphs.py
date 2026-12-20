"""Check request order, amortization and replay proofs with no CUDA dependencies."""

import unittest
from copy import deepcopy

import check_hf_route_graphs as g


def fixture(i, mix=False):
    d = {
        "index": i,
        "mode": g.pf.config(i)[0],
        "prompt": {},
        "tail": {},
        "events": {},
        "graphs": {},
        "answer": {},
        "calls": [],
        "complete": [],
    }
    for k in g.ordered(i, mix):
        d["prompt"][k] = {"id": 42}
        d["tail"][k] = {"id": 87}
        d["graphs"][k] = {"prepare_ns": 51, "bytes": 450, "proof": {}}
        for policy, label in g.schedule(i):
            d["calls"].append(
                {
                    "key": k,
                    "input": label,
                    "policy": policy,
                    "ns": 10 if policy == "graph" else 20,
                    "id": 42 if label == "a" else 87,
                }
            )
        if k in (g.MIX_ANSWERS if mix else g.ANSWERS):
            p = d["answer"][k] = {"tokens": 5, "cache": {}, "output": "digest"}
            for policy in g.routes.order(i, g.POLICIES):
                d["complete"].append(
                    {
                        "key": k,
                        "policy": policy,
                        "output": p["output"],
                        "first_ns": 1,
                        "last_ns": 2,
                        "total_ns": 3,
                        "cache": g.ev.fingerprint({}),
                    }
                )
    return d


class Checks(unittest.TestCase):
    @unittest.skipUnless(
        (g.MIX_OUT / "0-w3.json").exists(), "Needs a long-input recording"
    )
    def test_first_token_from_short_control(self):
        # The short CLI prompt isn't one of the captured mixer lengths.
        # A valid prompt hash alone cannot certify the CLI's first token.
        data = g.ev.read(g.MIX_OUT / "0-w3.json")
        self.assertNotIn("conv", data["prompt"])
        g.audit(data, g.MIX_OUT.parent, 0, False, mix=True)
        data["cli"]["generated_ids"][0] ^= 1
        data["verified"] = g.ev.fingerprint(
            {k: v for k, v in data.items() if k != "verified"}
        )
        with self.assertRaisesRegex(ValueError, "Incorrect first prompt"):
            g.audit(data, g.MIX_OUT.parent, 0, False, mix=True)

    def test_segmented_host_capture(self):
        for i in (3, 4):
            states = [{"capacity": 16 << 20, "used": 11 << 20, "extra": []}]
            for key in g.ordered(i, True):
                v = states[-1]
                length = g._host_bytes(g.MIXERS[key])
                used = v["used"] + length
                if used <= v["capacity"]:
                    states.append({**v, "used": used})
                else:
                    states.append({**v, "extra": [*v["extra"], length]})
            g.audit_host("bf16", i, states)
            self.assertGreater(len(states[-1]["extra"]), 1)
            states[-1]["extra"][-1] -= 256
            self.assertRaises(ValueError, g.audit_host, "bf16", i, states)
            self.assertRaises(ValueError, g.audit_host, "w3-shared", i, states)
            g.audit_host("w3-shared", i, [None] * len(states))

    def test_balanced(self):
        for i in g.routes.INDICES:
            rows = g.schedule(i)
            self.assertEqual(len(rows), 32)
            for p in g.POLICIES:
                self.assertEqual([l for a, l in rows if a == p].count("a"), 8)
                self.assertEqual([l for a, l in rows if a == p].count("b"), 8)
            g.clock(fixture(i), i)
            self.assertRaises(ValueError, g.clock, fixture(i), 7 - i)

    def test_mutations(self):
        d = fixture(0)
        for group, field, value in (
            ("calls", "ns", True),
            ("calls", "input", "b"),
            ("calls", "id", 87),
            ("complete", "output", "stale"),
            ("complete", "policy", "graph"),
        ):
            x = deepcopy(d)
            x[group][0][field] = value
            self.assertRaises(ValueError, g.clock, x, 0)
        d["calls"].pop()
        self.assertRaises(ValueError, g.clock, d, 0)

    def test_boundaries(self):
        rows = []
        for i in g.routes.INDICES:
            d = fixture(i, True)
            g.clock(d, i, True)
            self.assertRaises(ValueError, g.clock, d, i)
            self.assertRaises(ValueError, g.clock, fixture(i), i, True)
            self.assertEqual(len(d["calls"]), 352)
            self.assertEqual(len(d["complete"]), 4)
            rows.append(d)
        for cell in g.aggregate(rows, True).values():
            self.assertEqual(set(cell["cases"]), set(g.LONG))
            for n in (256, 257, 511, 512, 513, 1023, 1024, 1025, 2048):
                self.assertEqual(cell["cases"][f"prefix{n}"]["payback"], 6)
        self.assertEqual([g.MIXERS[k] for k in g.MIX_ANSWERS], [2045, 2045])
        self.assertEqual(g.LONG["4096-explain"], g.LONG["4096-table"])
        self.assertNotEqual(g.MIX_OUT, g.OUT)

    def test_payback(self):
        rows = [fixture(i) for i in g.routes.INDICES]
        result = g.aggregate(rows)
        for d in result.values():
            self.assertEqual(d["cases"]["conv"]["payback"], 6)
            self.assertEqual(d["generated"], 10)
        for d in rows:
            for r in d["calls"]:
                r["ns"] = 10
        self.assertIsNone(g.aggregate(rows)["bf16"]["cases"]["prefix129"]["payback"])
        rows[0]["graphs"]["conv"]["proof"]["stale"] = True
        self.assertRaises(ValueError, g.aggregate, rows)


if __name__ == "__main__":
    unittest.main()
