"""Check the offline CLI archive against common reporting and build mixups."""

import copy
import json
import unittest

import check_hf_benchmark as audit

ARCHIVES = (
    (audit.PANELS, audit.REPORT.with_name("hf-panels.json"), 147, False),
    (audit.PANELS, audit.REPORT.with_name("hf-panels-hub.json"), 98, True),
    (audit.SOURCE, audit.REPORT, 39, False),
    (audit.PROJECTIONS, audit.REPORT.with_name("hf-projections.json"), 57, False),
    (audit.PROJECTIONS, audit.REPORT.with_name("hf-hub-format.json"), 38, True),
    (audit.ATTENTION, audit.REPORT.with_name("hf-attention.json"), 75, False),
    (audit.ATTENTION, audit.REPORT.with_name("hf-attention-hub.json"), 50, True),
    (audit.VECTORS, audit.REPORT.with_name("hf-vectors.json"), 111, False),
    (audit.VECTORS, audit.REPORT.with_name("hf-vectors-hub.json"), 74, True),
)


class BenchmarkRecord(unittest.TestCase):
    def test_distinct_archives(self):
        for source, path, count, hub_format in ARCHIVES:
            data = json.loads(path.read_text())
            self.assertEqual(
                audit.verify(data, False, source, hub_format=hub_format), count
            )
            other = audit.PROJECTIONS if source == audit.SOURCE else audit.SOURCE
            with self.assertRaises(ValueError):
                audit.verify(data, False, other, hub_format=hub_format)
            with self.assertRaises(ValueError):
                audit.verify(data, False, source, hub_format=not hub_format)

    def test_graph_fallback(self):
        path = audit.REPORT.with_name("hf-panels.json")
        data = json.loads(path.read_text())
        workloads = data["runs"]["hf-next"]["packages"]["gb10-qwen4-lowbit"][
            "workloads"
        ]
        workloads["AttentionProjection.panel_joint32"]["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            audit.verify(data, False, audit.PANELS)

    def test_invalid_fields(self):
        for source, path, _, hub_format in ARCHIVES:
            good = json.loads(path.read_text())
            for key, val in (("source", "0" * 40), ("patch_sha256", "0" * 64)):
                with (
                    self.subTest(path=path.name, key=key),
                    self.assertRaises(ValueError),
                ):
                    audit.verify(
                        {**good, key: val}, False, source, hub_format=hub_format
                    )
            cases = audit.HUB_CASES if hub_format else audit.CASES
            for case, (_, patched, _) in cases.items():
                for field, value in (
                    ("bitwise_patch", not patched),
                    ("build", "abbacca"),
                    ("torch", "other"),
                    ("benchmark_sha256", "0" * 64),
                    ("workloads", {}),
                    ("verified", False),
                    ("iterations", -1),
                    ("iterations", float(cases[case][2])),
                    ("cli_source", "9" * 40),
                    ("timing_mode", "unknown"),
                    ("wall_mean_ms", float("nan")),
                ):
                    data = copy.deepcopy(good)
                    row = data["runs"][case]
                    package = row["packages"]["gb10-qwen4-lowbit"]
                    workload = next(iter(package["workloads"].values()))
                    (item,) = [obj for obj in (row, package, workload) if field in obj]
                    item[field] = value
                    with (
                        self.subTest(path=path.name, case=case, field=field),
                        self.assertRaises(ValueError),
                    ):
                        audit.verify(data, False, source, hub_format=hub_format)


if __name__ == "__main__":
    unittest.main()
