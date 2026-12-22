"""Reject setup time in service metrics, wrong group boundaries and changed outputs."""

import unittest

import prefill_join_check as joined


class Validation(unittest.TestCase):
    def sample(self):
        w = {
            "events": [[10, 35]] * 16 + [[30, 35]] * 16,
            "tokens": "1" * 64,
            "elapsed": 40,
        }
        ref = {"proofs": [{"waves": [w.copy() for _ in range(4)]}]}
        return {"mode": "join16", "waves": [w.copy() for _ in range(4)]}, ref

    def test_join(self):
        row, ref = self.sample()
        joined.trial(row, "join16", ref)
        row["waves"][0]["elapsed"] = 34
        with self.assertRaises(ValueError):
            joined.trial(row, "join16", ref)

    def test_order(self):
        row, ref = self.sample()
        row["mode"] = "cut8"
        with self.assertRaises(ValueError):
            joined.trial(row, "join16", ref)
        with self.assertRaises(ValueError):
            joined.trial(row, "cut8", ref)

    def test_changed_token(self):
        row, ref = self.sample()
        row["waves"][3]["tokens"] = "7" * 64
        with self.assertRaises(ValueError):
            joined.trial(row, "join16", ref)

    def test_full(self):
        row, ref = self.sample()
        ref["serial"] = list(range(128))
        row["calls"] = joined.expected("join16")
        row["setup_ns"] = 14
        for i, w in enumerate(row["waves"]):
            w["proof"] = ref["serial"][i * 32 : i * 32 + 32]
        joined.trial(row, "join16", ref, True)
        row["calls"]["prompt_cut"] = 1
        with self.assertRaises(ValueError):
            joined.trial(row, "join16", ref, True)
        row["calls"] = joined.expected("join16")
        row["waves"][0]["proof"][0] = 1
        with self.assertRaises(ValueError):
            joined.trial(row, "join16", ref, True)

    def test_counts(self):
        self.assertEqual(joined.expected("base16")["prompt_projection"], 0)
        self.assertEqual(joined.expected("join8")["prompt_qkv_z"], 480)
        self.assertEqual(joined.expected("cut8")["prompt_cut"], 480)
        self.assertEqual(joined.expected("cut16")["prompt_projection"], 320)


if __name__ == "__main__":
    unittest.main()
