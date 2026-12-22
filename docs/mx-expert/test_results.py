"""Reject malformed clocks, missing controls and bad equality claims offline."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check


class Results(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(check.DEFAULT.read_text())
        self.anchor = check.DATA / "hf-mx-operands" / "3-staged.json"
        self.w = self.data["bits"]["4"]
        self.example = self.w["cases"]["8192-15"]

    def reject(self):
        with self.assertRaises(ValueError):
            check.check(self.data, self.anchor)

    def test_record(self):
        self.assertEqual(check.sha(check.DEFAULT), check.PIN)
        self.assertEqual(
            check.check(self.data, self.anchor)["3"]["projection_elements"], 37748736
        )

    def test_build_script_digest(self):
        self.data["sources"]["build.sh"] = check.sha(check.HERE / "build.sh")
        check.check(self.data, self.anchor)
        self.data["sources"]["build.sh"] = "0" * 64
        self.reject()

    def test_swap_width(self):
        self.w["cases"]["8192-15"] = self.data["bits"]["3"]["cases"]["8192-15"]
        self.reject()

    def test_accumulator(self):
        self.example["up"]["cuda_fp32"] = "0" * 64
        self.reject()

    def test_detached_hidden(self):
        self.example["down"]["activation"]["input"] = "0" * 64
        self.reject()

    def test_missing_row(self):
        self.w["cases"].pop("32768-39")
        self.reject()

    def test_wrong_activation(self):
        self.example["up"]["activation"]["input"] = "0" * 64
        self.reject()

    def test_unqualified_control(self):
        self.example["up"]["torch_mx"] = {
            "status": "equal",
            "bits": "0" * 64,
            "mismatches": 0,
        }
        self.reject()

    def test_bad_clocks(self):
        self.example["block_us"]["native"][7] = True
        self.reject()

    def test_exclude_baseline(self):
        del self.w["rotate_us"]["two_mm"]
        self.reject()

    def test_zero_iter(self):
        self.w["prefix_us"]["64"]["matched"].pop()
        self.reject()

    def test_payload(self):
        self.example["up"]["weight"]["bytes"] += 1
        self.reject()

    def test_reused_result(self):
        self.example["bf16_hidden"] = "0" * 64
        self.reject()

    def test_replaced_code(self):
        self.data["sources"]["device.rs"] = "0" * 64
        self.reject()

    def test_false_equivalence(self):
        self.example["changed"] = 0
        self.reject()


if __name__ == "__main__":
    unittest.main()
