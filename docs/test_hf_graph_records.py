"""Negative controls for the offline CUDA graph check."""

import copy
import json
import unittest

import check_hf_graph_records as check


class RecordControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = check.read(check.REPORT)

    def test_decisions(self):
        for mode, run in self.record["runs"].items():
            for idx in range(len(run["records"])):
                with self.subTest(mode=mode, index=idx):
                    data = copy.deepcopy(self.record)
                    case = data["runs"][mode]["records"][idx]
                    case["rejected"] = not case["rejected"]
                    with self.assertRaises(ValueError):
                        check.verify(data)

    def test_metadata_and_shape(self):
        for field, value in (("calls", 9), ("device", "Other"), ("records", [])):
            with self.subTest(field=field):
                data = copy.deepcopy(self.record)
                data["runs"]["guard"][field] = value
                with self.assertRaises(ValueError):
                    check.verify(data)
        for key, value in (
            ("observed", "0000"),
            ("graph", 1),
            ("exact", 0),
            ("shared", True),
        ):
            data = copy.deepcopy(self.record)
            data["runs"]["both"]["records"][0][key] = value
            with self.assertRaises(ValueError):
                check.verify(data)
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":1}', object_pairs_hook=check.unique)

    def test_changed_source(self):
        data = copy.deepcopy(self.record)
        data["cli_sha256"]["guard"] = data["cli_sha256"]["stock"]
        with self.assertRaises(ValueError):
            check.verify(data)


if __name__ == "__main__":
    unittest.main()
