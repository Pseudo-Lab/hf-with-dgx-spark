"""Negative controls for measured HF underflow verification decisions."""

import json
import unittest

import check_hf_underflow as report


class Verification(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(report.OUT.read_text())
        self.runs = self.data["measurements"]["single"]["runs"]

    def reject(self):
        with self.assertRaises(ValueError):
            report.audit(self.data)

    def test_decisions(self):
        report.audit(self.data)
        self.runs["original1"] = self.runs["original0"]
        self.reject()

    def test_tuned(self):
        self.runs["tuned1"]["trace"]["actual"] = self.runs["original1"]["trace"][
            "actual"
        ]
        self.reject()

    def test_cleared_zero(self):
        self.data["measurements"]["stable"]["runs"]["original1"]["trace"]["changed"][0][
            0
        ] = 0
        self.reject()

    def test_wrong_runner(self):
        self.data["measurements"]["stock"]["runner"] = report.CLI["single"]
        self.reject()

    def test_wrong_error(self):
        self.runs["original1"]["error"] = "CUDA failure"
        self.reject()

    def test_missing_control(self):
        del self.runs["original0"]
        self.reject()


if __name__ == "__main__":
    unittest.main()
