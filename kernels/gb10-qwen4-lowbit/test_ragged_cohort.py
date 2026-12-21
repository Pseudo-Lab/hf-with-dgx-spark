"""Adversarial edits of paired clocks and independent cohort proofs."""

import unittest
from copy import deepcopy

import ragged_cohort_check as c


class TestMixed(unittest.TestCase):
    def setUp(self):
        self.serial = {k: {"output": str(i)} for i, k in enumerate(c.REQUESTS)}
        self.d = {"serial": self.serial, "checked": []}
        self.commits = ["33333333"] * 85
        for m in c.MODES:
            for i in (0, 1):
                keys = c.http.keys(i)
                digest = c.ev.fingerprint(
                    {
                        "slots": keys,
                        "commits": self.commits,
                        "proofs": [self.serial[k] for k in keys],
                    }
                )
                self.d["checked"].append(
                    {
                        "mode": m,
                        "order": i,
                        "calls": c.jobs(m),
                        "proof": digest,
                        "commits": self.commits.copy(),
                    }
                )
        self.control = c.verify_checks(self.d)

    def test_layout(self):
        for i in (0, 1):
            ns = [c.REQUESTS[k][0] for k in c.http.keys(i)]
            groups = (ns[:4], ns[4:])
            self.assertEqual(
                [sum(n <= 64 for n in g) for g in groups], [3, 1] if i else [1, 3]
            )
            self.assertEqual(sum((n + 63) // 64 for n in ns), 12)
        self.assertEqual(c.jobs("ragged8")["prompt_rows"], 30)
        self.assertEqual(c.jobs("ragged4")["prompt_rows"], 60)
        self.assertNotIn("prompt_rows", c.jobs("shared8"))
        self.assertEqual(c.plan(c.http.slots.DENSE, "ragged4"), (4, "bf16-ragged"))

    def test_proof(self):
        for change in (
            {"order": True},
            {"commits": ["33333333"] * 84},
            {"mode": "base"},
            {"calls": c.jobs("shared8")},
            {"proof": "a" * 64},
        ):
            d = deepcopy(self.d)
            d["checked"][-1].update(change)
            with self.assertRaises(ValueError):
                c.verify_checks(d)
        self.serial["request2"]["output"] = "changed"
        with self.assertRaises(ValueError):
            c.verify_checks(self.d)

    def test_timing(self):
        rows = [
            {
                "mode": m,
                "order": i,
                "ns": 100 if m == "ragged8" else 110,
                "slots": c.http.keys(i),
                "outputs": [self.serial[k]["output"] for k in c.http.keys(i)],
                "commits": self.commits.copy(),
            }
            for m, i in c.ORDER
        ]
        s = c.validate_clocks(rows, c.ORDER, self.control, "generate")
        self.assertEqual(s["ragged8"]["shared8_wins"], 4)
        self.assertEqual(s["ragged8"]["base_speed"], 1.1)
        for change in (
            {"order": True},
            {"ns": True},
            {"outputs": []},
            {"slots": []},
            {"commits": []},
        ):
            d = deepcopy(rows)
            d[0].update(change)
            with self.assertRaises(ValueError):
                c.validate_clocks(d, c.ORDER, self.control, "generate")
        with self.assertRaises(ValueError):
            c.validate_clocks(rows[1:], c.ORDER, self.control, "generate")
        with self.assertRaises(ValueError):
            c.stream([{}], self.control, False)
        with self.assertRaises(ValueError):
            c.stream([], self.control, True)


if __name__ == "__main__":
    unittest.main()
