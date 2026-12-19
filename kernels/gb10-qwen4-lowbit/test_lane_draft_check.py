"""Reject incomplete draft histories and silent cache drift."""

import unittest

import lane_draft_check as c


class TestDraft(unittest.TestCase):
    def test_panels(self):
        self.assertEqual(c.schedule(None), c.ORDER)
        for bad in (False, 0, 1, 4, 2.0):
            with self.assertRaises(ValueError):
                c.schedule(bad)
        for bits in (2, 3):
            self.assertEqual(c.schedule(bits), ("compact", "panel", "panel", "compact"))
            self.assertEqual(c.config(True, bits=bits)["target"], f"packed{bits}")
            for mode in ("compact", "panel"):
                calls = c.vector_calls(mode, bits)
                p = {"mode": mode, "capture": calls, "timed": [{"events": "7770"}]}
                c.panel_proof(p, bits, ["7770"])
                self.assertEqual(sum(calls.values()), 960 if mode == "panel" else 0)
                with self.assertRaises(ValueError):
                    c.panel_proof(p, bits, ["7750"])
                p["capture"] = calls | {"gather_vectors": 319}
                with self.assertRaises(ValueError):
                    c.panel_proof(p, bits, ["7770"])

    def test_steps(self):
        self.assertEqual(c.events("", 3, 32, False)["blocks"], 0)
        self.assertEqual(c.events("2110", 3, 32, True)["proposals"], 2)
        self.assertEqual(c.events("1110", 4, 4, True)["matched"], 1)
        self.assertEqual(c.events("7770" * 3 + "fffe", 41, 64, True)["copied"], 14)
        for s, n, limit, active in (
            ("1110", 3, 32, False),
            ("1110", 2, 32, True),
            ("1110", 4, 32, True),
            ("fffe", 17, 64, True),
            ("3110", 3, 32, True),
            ("1120", 3, 32, True),
            ("1000", 2, 32, True),
            ("7770" * 3 + "fffe", 41, 40, True),
            ("111", 3, 32, True),
            ("111１", 3, 32, True),
            ("", 4, 4, True),
        ):
            with self.subTest(s=s, n=n), self.assertRaises(ValueError):
                c.events(s, n, limit, active)

    def test_row(self):
        first = {
            "result": {
                "task": "kmmlu",
                "length": 3,
                "ids_sha256": "a",
                "output_sha256": "b",
                "eos": True,
            },
            "cache": {"live": "c"},
        }
        row = {
            "ids_sha256": "a",
            "output_sha256": "b",
            "eos": True,
            "output_tokens": 3,
            "cache": c.ev.fingerprint(first["cache"]),
            "first_ns": 3,
            "last_ns": 9,
            "total_ns": 10,
            "events": "2110",
        }
        self.assertEqual(c.check_timing([row], [first], True)["matched"], 1)
        for key, value in (
            ("cache", "b"),
            ("output_sha256", "a"),
            ("eos", False),
            ("first_ns", 0),
            ("events", "1100"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.check_timing([row | {key: value}], [first], True)


if __name__ == "__main__":
    unittest.main()
