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

    def test_h16_replay(self):
        data = json.loads(audit.REPORT.with_name("hf-h16-replay.json").read_text())
        self.assertEqual(audit.verify(data, False, audit.H16, replay=True), 252)
        for source, replay in ((audit.MIXERS, True), (audit.H16, False)):
            with self.assertRaises(ValueError):
                audit.verify(data, False, source, replay=replay)
        for case in data["runs"].values():
            rows = case["packages"]["gb10-qwen4-lowbit"]["workloads"]
            self.assertEqual(sum(k.startswith("H16Experts.") for k in rows), 8)
            for key in ("H16Experts.triton_down1", "H16Experts.up8"):
                for field, value in (("timing_mode", "eager"), ("verified", False)):
                    row = rows[key]
                    old = row[field]
                    row[field] = value
                    with self.assertRaises(ValueError):
                        audit.verify(data, False, audit.H16, replay=True)
                    row[field] = old

    def test_ranked_archive(self):
        data = json.loads(audit.REPORT.with_name("hf-ranked.json").read_text())

        def check(source=audit.RANKED, snapshot=True):
            return audit.verify(data, False, source, replay=True, snapshot=snapshot)

        self.assertEqual(check(), 316)
        with self.assertRaises(ValueError):
            check(audit.TABLE)
        with self.assertRaises(ValueError):
            check(snapshot=False)
        for case in data["runs"].values():
            rows = case["packages"]["gb10-qwen4-attention"]["workloads"]
            self.assertEqual(
                sum(k.startswith("Qwen4RankedAttention.") for k in rows), 12
            )
            for key in ("joint8", "rust32", "split16"):
                row = rows["Qwen4RankedAttention." + key]
                row["timing_mode"] = "eager"
                with self.assertRaises(ValueError):
                    check()
                row["timing_mode"] = "cuda_graph"
                row["verified"] = False
                with self.assertRaises(ValueError):
                    check()
                row["verified"] = True

    def test_table_archive(self):
        data = json.loads(audit.REPORT.with_name("hf-h16-table.json").read_text())

        def check(source=audit.TABLE, snapshot=True):
            return audit.verify(data, False, source, replay=True, snapshot=snapshot)

        self.assertEqual(check(), 268)
        with self.assertRaises(ValueError):
            check(audit.H16)
        with self.assertRaises(ValueError):
            check(snapshot=False)
        for case in data["runs"].values():
            rows = case["packages"]["gb10-qwen4-lowbit"]["workloads"]
            self.assertEqual(sum(k.startswith("H16Experts.") for k in rows), 12)
            for key in ("table_down1", "table_up8"):
                row = rows["H16Experts." + key]
                row["timing_mode"] = "eager"
                with self.assertRaises(ValueError):
                    check()
                row["timing_mode"] = "cuda_graph"

    def test_snapshot(self):
        for enabled in (True, False):
            path = "hf-h16-snapshot.json" if enabled else "hf-h16-replay.json"
            data = json.loads(audit.REPORT.with_name(path).read_text())
            self.assertEqual(
                audit.verify(data, False, audit.H16, replay=True, snapshot=enabled), 252
            )
            with self.assertRaises(ValueError):
                audit.verify(data, False, audit.H16, replay=True, snapshot=not enabled)
            data["runs"]["bits"]["cli_sha256"] = data["runs"]["both"]["cli_sha256"]
            with self.assertRaises(ValueError):
                audit.verify(data, False, audit.H16, replay=True, snapshot=enabled)

    def test_mixer_replay(self):
        data = json.loads(audit.REPORT.with_name("hf-mixers-replay.json").read_text())
        self.assertEqual(audit.verify(data, False, audit.MIXERS, replay=True), 220)
        for source, replay in ((audit.PANELS, True), (audit.MIXERS, False)):
            with self.assertRaises(ValueError):
                audit.verify(data, False, source, replay=replay)
        rows = data["runs"]["both"]["packages"]["gb10-qwen4-lowbit"]["workloads"]
        rows["ResidualMixer.rows65"]["timing_mode"] = "eager"
        with self.assertRaises(ValueError):
            audit.verify(data, False, audit.MIXERS, replay=True)

    def test_replay_matrix(self):
        data = json.loads(audit.REPORT.with_name("hf-panels-replay.json").read_text())

        def verify(record):
            return audit.verify(record, False, audit.PANELS, replay=True)

        self.assertEqual(verify(data), 196)
        for key in ("bits", "guard", "both", "stock"):
            for field in ("verify_replay", "bitwise_patch", "cli_sha256", "cli_source"):
                bad = copy.deepcopy(data)
                run = bad["runs"][key]
                run[field] = (
                    int(run[field])
                    if type(run[field]) is bool
                    else "0" * len(run[field])
                )
                with self.assertRaises(ValueError):
                    verify(bad)
        for pkg, case, mode in (
            ("gb10-qwen4-lowbit", "FirstMaximum.panel32", "eager"),
            ("gb10-qwen4-attention", "Qwen4GroupSelection.prompt", "cuda_graph"),
            ("gb10-binary-draft", "DraftSearch.mtp_q", "cuda_graph"),
        ):
            bad = copy.deepcopy(data)
            bad["runs"]["both"]["packages"][pkg]["workloads"][case]["timing_mode"] = (
                mode
            )
            with self.assertRaises(ValueError):
                verify(bad)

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
