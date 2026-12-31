"""Reject setup time in service metrics, wrong group boundaries and changed outputs."""

import unittest

import prefill_chunk_check as joined


class Validation(unittest.TestCase):
    def sample(self):
        w = {
            "events": [[10, 35]] * 16 + [[30, 35]] * 16,
            "tokens": "1" * 64,
            "elapsed": 40,
        }
        ref = {"proofs": [{"waves": [w.copy() for _ in range(4)]}]}
        return {"mode": "chunk16", "waves": [w.copy() for _ in range(4)]}, ref

    def test_join(self):
        row, ref = self.sample()
        joined.trial(row, "chunk16", ref)
        row["waves"][0]["elapsed"] = 34
        with self.assertRaises(ValueError):
            joined.trial(row, "chunk16", ref)

    def test_order(self):
        row, ref = self.sample()
        row["mode"] = "cut8"
        with self.assertRaises(ValueError):
            joined.trial(row, "chunk16", ref)
        with self.assertRaises(ValueError):
            joined.trial(row, "cut8", ref)

    def test_changed_token(self):
        row, ref = self.sample()
        row["waves"][3]["tokens"] = "7" * 64
        with self.assertRaises(ValueError):
            joined.trial(row, "chunk16", ref)

    def test_full(self):
        row, ref = self.sample()
        ref["serial"] = list(range(128))
        row["calls"] = joined.expected("chunk16")
        row["setup_ns"] = 14
        for i, w in enumerate(row["waves"]):
            w["proof"] = ref["serial"][i * 32 : i * 32 + 32]
        joined.trial(row, "chunk16", ref, True)
        row["calls"]["prompt_chunk"] = 1
        with self.assertRaises(ValueError):
            joined.trial(row, "chunk16", ref, True)
        row["calls"] = joined.expected("chunk16")
        row["waves"][0]["proof"][0] = 1
        with self.assertRaises(ValueError):
            joined.trial(row, "chunk16", ref, True)

    def test_lengths(self):
        table = []
        for b in (8, 16):
            for n in range(33, 129):
                ref = "bf800001" if n in range(34, 65) else "bf800000"
                table.append(
                    [
                        b,
                        n,
                        ref,
                        "bf800000",
                        ref,
                        b * 32 * ((n + 63) // 64) * 64,
                        b * 32 * 31 if ref == "bf800001" else 0,
                    ]
                )
        joined.boundary(table)
        for idx in (0, 1, 31, 32, 95, 191):
            row = table[idx]
            saved = row[4]
            row[4] = "00000000"
            with self.assertRaises(ValueError):
                joined.boundary(table)
            row[4] = saved

    def test_counts(self):
        self.assertEqual(joined.expected("cut16")["prompt_chunk"], 0)
        self.assertEqual(joined.expected("chunk16")["prompt_chunk"], 240)
        self.assertEqual(joined.expected("chunk8")["prompt_chunk"], 480)
        self.assertEqual(joined.expected("chunk8")["prompt_qkv_z"], 480)
        self.assertEqual(joined.expected("cut8")["prompt_cut"], 480)
        self.assertEqual(joined.expected("cut16")["prompt_projection"], 320)


if __name__ == "__main__":
    unittest.main()
