"""Errors in proof hashes, arm selection and timing cannot change grades silently."""

import unittest

import expert_answers_check as c


class Test(unittest.TestCase):
    def setUp(self):
        self.full = {
            "phase": "draft",
            "profile": "joint",
            "build": {},
            "sources": {},
            "traces": {},
            "installation": {},
            "answers": [{"result": 1}],
            "verified": "y",
        }
        self.ref = {
            **self.full,
            "phase": "plain",
            "timed": [],
            "baseline": "y",
            "proof": c.ev.fingerprint(self.full["answers"]),
        }
        del self.ref["answers"]

    def test_different_logits(self):
        c.compare(self.ref, self.full, "plain")
        self.full["answers"][0]["result"] = 0
        with self.assertRaises(ValueError):
            c.compare(self.ref, self.full, "plain")

    def test_fields(self):
        for k in (
            "profile",
            "build",
            "sources",
            "traces",
            "installation",
            "baseline",
            "timed",
        ):
            with self.assertRaises(ValueError):
                c.compare({**self.ref, k: "w"}, self.full, "plain")

    def test_extra(self):
        with self.assertRaises(ValueError):
            c.compare({**self.ref, "answers": []}, self.full, "plain")

    def test_calls(self):
        v = {
            "config": c.config(True),
            "layout": c.draft.compact.layout(c.draft.compact.LARGE),
            "calls": ["w3_up", "w3_down"] * 320,
            "rust_matrices": 80,
        }
        c.graphs(v, True)
        for k, bad in (
            ("rust_matrices", 79),
            ("layout", None),
            ("calls", v["calls"][:-2]),
            ("calls", v["calls"][::-1]),
        ):
            with self.assertRaises(ValueError):
                c.graphs({**v, k: bad}, True)

    def test_plain(self):
        v = {"config": c.config(False), "layout": None, "calls": [], "rust_matrices": 0}
        c.graphs(v, False)
        with self.assertRaises(ValueError):
            c.graphs({**v, "calls": ["w3_up"]}, False)


if __name__ == "__main__":
    unittest.main()
