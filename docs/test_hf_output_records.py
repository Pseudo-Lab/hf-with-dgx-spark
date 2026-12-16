"""Reject forged pass flags, observations, timings and source identities."""

import copy
import unittest

import check_hf_output_records as eager


class OutputCopy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = eager.graph.read(eager.OUT)

    def test_reads(self):
        self.assertEqual(eager.verify(self.runs), 480)
        for key, (device, label, fixed, stable) in eager.scenarios():
            exact = label in ("bits", "both")
            rows = self.runs["runs"][key]["rows"]
            self.assertEqual(
                sum(r["rejected"] for r in rows),
                (3 if exact else 1) * (5 if fixed else 1),
            )
            self.assertTrue(all(r["timers"] == [] for r in rows if r["rejected"]))

    def test_edited_row(self):
        for path, field, value in (
            ("cpu-stock", "rejected", 0),
            ("cuda-both-snap", "observed", "3fa0"),
            ("cuda-guard", "mode", "overlap"),
            ("cuda-bits", "timers", []),
        ):
            edited = copy.deepcopy(self.runs)
            edited["runs"][path]["rows"][0][field] = value
            with self.assertRaises(ValueError):
                eager.verify(edited)

    def test_missing_or_changed_cli(self):
        for field in ("script", "cli", "device", "bitwise", "snapshot"):
            edited = copy.deepcopy(self.runs)
            del edited["runs"]["cpu-stock-snap"][field]
            with self.assertRaises(ValueError):
                eager.verify(edited)


if __name__ == "__main__":
    unittest.main()
