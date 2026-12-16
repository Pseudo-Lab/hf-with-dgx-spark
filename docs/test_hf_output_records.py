"""Reject forged pass flags, observations, timings and source identities."""

import copy
import unittest

import check_hf_output_records as eager
import reproduce_hf_output as wheel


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

    def test_wheel(self):
        for fixed, n in ((False, 1), (True, 5)):
            original = eager.expected("cpu", "stock", fixed, stable=True)
            self.assertIn(f"{n}/5", wheel.report(original, fixed))
            with self.assertRaises(ValueError):
                wheel.report(original, not fixed)
            for field, value in (
                ("cli", "0" * 64),
                ("torch", ""),
                ("snapshot", int(fixed)),
            ):
                with self.assertRaises(ValueError):
                    wheel.report({**original, field: value}, fixed)
            original["rows"][0]["rejected"] = True
            with self.assertRaises(ValueError):
                wheel.report(original, fixed)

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
