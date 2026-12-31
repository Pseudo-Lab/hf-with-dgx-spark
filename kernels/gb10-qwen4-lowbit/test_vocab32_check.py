"""Negative controls for the crossed vocabulary and state measurements."""

import unittest

import vocab32_check as v


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"tokens": 512, "output": str(i)} for i in range(v.N)]
        self.run = {
            "ns": 1000,
            "steps": 511,
            "events": [
                dict(
                    x,
                    start_ns=i + 1,
                    first_ns=100 + i,
                    last_ns=900 + i,
                    slot=i,
                    first_step=0,
                    last_step=511,
                )
                for i, x in enumerate(self.rows)
            ],
        }

    def bad(self, fn, *args):
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            fn(*args)

    def test_projection(self):
        d = {
            "elements": v.N * v.ev.V,
            "input": "2" * 64,
            "old": "7" * 64,
            "new": "7" * 64,
            "replays": v.REPLAY,
            "events": [[t, 8 if t else 10] for t in v.MICRO],
        }
        self.assertAlmostEqual(v.projection(d)["speedup"], 1.25)
        for field, bad in [
            ("new", "f" * 64),
            ("replays", 6),
            ("elements", 1),
            ("events", d["events"][1:]),
            ("events", [[0, False]] + d["events"][1:]),
        ]:
            self.bad(v.projection, dict(d, **{field: bad}))

    def test_order(self):
        runs = [
            dict(self.run, layout=t, ns=1200 if t.endswith("wide") else 1500)
            for t in v.TRIALS
        ]
        self.assertEqual(v.summary(runs)["p4/p4-wide"]["pairs"], [1.25, 1.25])
        self.bad(v.summary, runs[1:])
        self.bad(v.summary, runs[1:] + runs[:1])

    def test_proof(self):
        record = {
            "heads": 4,
            "plans": 160,
            "results": list(self.rows),
            "schedule": [[i, 0, 511] for i in range(v.N)],
        }
        v.proof(self.rows, record)
        for field, bad in [
            ("heads", 5),
            ("plans", 80),
            ("results", self.rows[::-1]),
            ("schedule", record["schedule"][::-1]),
        ]:
            self.bad(v.proof, self.rows, dict(record, **{field: bad}))

    def test_timing(self):
        v.timing(self.rows, self.run)
        self.bad(v.timing, self.rows, dict(self.run, ns=909))
        for field, bad in [
            ("first_ns", 1),
            ("slot", True),
            ("output", "x"),
            ("tokens", 511),
            ("first_step", 1),
            ("last_step", 512),
        ]:
            events = list(self.run["events"])
            events[1] = dict(events[1], **{field: bad})
            self.bad(v.timing, self.rows, dict(self.run, events=events))

    def test_capture(self):
        p = v.settings("p8-wide")
        policy, _ = v.preset.kernels(p)
        row = {
            "profile": p,
            "setup_ns": 1,
            "calls": v.preset.state.panels.names(v.preset.tile.layout(policy), True),
            "attention_grid": v.preset.state.panels.launches(True),
            "expert_grid": v.preset.tile.launches(policy),
            "vocab_grid": [["vocab4_d32", 320, 97, 32]],
            "delta_grid": {"batch_delta16_l8": 120},
            "extra_bytes": 4 + 7 * 32 * 30 * 32 * 260 * 4,
        }
        v.arm(row, p)
        for field, bad in [
            ("extra_bytes", 0),
            ("setup_ns", False),
            ("delta_grid", {"batch_delta16": 120}),
            ("vocab_grid", [["vocab4_d32", 320, 97, 128]]),
            ("expert_grid", []),
        ]:
            self.bad(v.arm, dict(row, **{field: bad}), p)


if __name__ == "__main__":
    unittest.main()
