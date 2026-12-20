"""Audit the offline four-package run and reject cross-profile or modified evidence."""

import unittest
from copy import deepcopy

import check_hf_wide as wide


class Checks(unittest.TestCase):
    def test_route(self):
        trace = {
            "history": [[2, 2, 1, 0], [1023, 1023, 1023, 1022]],
            "cycles": [1],
            "paired": [],
            "groups": [],
        }
        path = wide.route(trace)
        wide.check_path(path, 1027, "wide")
        self.assertRaises(ValueError, wide.check_path, path, 1027, "base")
        for key, value in (
            ("cycles1024", 0),
            ("largest", 1025),
            ("matches", 1022),
            ("periodic_blocks", 0),
            ("verification_blocks", True),
            ("paired_steps", 3),
            ("sha256", ""),
        ):
            with self.subTest(key=key):
                self.assertRaises(
                    ValueError, wide.check_path, path | {key: value}, 1027, "wide"
                )

    def test_distinct(self):
        for mode in wide.snapshot.PINS:
            base, fast = [wide.command(mode, k) for k in ("base", "wide")]
            self.assertEqual(base[:2], ["--spark", fast[1]])
            self.assertEqual(fast[0], "--spark-1024")
            self.assertEqual(fast[1], "bf16" if mode == "bf16" else "w3")

    def test_vector_jobs(self):
        half = (
            "wide",
            "start",
            "jobs",
            "expert",
            "broad",
            "vectors",
            "compact",
            "prepared",
        )
        self.assertEqual(wide.order("jobs", "bf16"), half + half[::-1])
        self.assertEqual(wide.order("jobs", "w3-shared"), wide.order("jobs"))
        self.assertEqual(
            wide.command("bf16", "vectors"),
            ["--spark-1024", "bf16", "--bf16-tile-vectors"],
        )
        for fn in (wide.command, wide.job_kernels):
            self.assertRaises(ValueError, fn, "w3-shared", "vectors")
        self.assertEqual(wide.schedule("jobs"), wide.schedule("vectors"))
        self.assertLess(wide.sources("start"), wide.sources("jobs"))
        for mode in wide.snapshot.PINS:
            self.assertEqual(
                wide.job_kernels(mode, "start"), wide.job_kernels(mode, "wide")
            )
            baseline = tuple(
                arm for arm in wide.order("jobs", mode) if arm in ("wide", "start")
            )
            self.assertEqual(baseline, wide.order("start"))
        for arm in half:
            hits = wide.job_kernels("bf16", arm)
            for side in ("up", "down"):
                self.assertEqual(
                    hits["capture_vector_tiled_" + side], 120 if arm == "vectors" else 0
                )

    def test_resident(self):
        self.assertLess(wide.sources("jobs"), wide.sources("resident"))
        for mode in wide.snapshot.PINS:
            half = ("wide", "keep-attention", "keep-both", "keep-vocab")
            self.assertEqual(wide.order("resident", mode), half + half[::-1])
            ref = wide.spark.gold(wide.OUT.parent, mode)
            for arm in half:
                attention = arm in ("keep-attention", "keep-both")
                vocab = arm in ("keep-vocab", "keep-both")
                flags = wide.command(mode, "wide")
                extra = {}
                if attention:
                    if mode == "bf16":
                        extra.update(
                            bf16_panel="prepared", bf16_panel_bytes=2400 * 2**20
                        )
                        flags += ["--bf16-panel", "prepared"]
                    else:
                        extra.update(prepared_int8_bytes=2400 * 2**20)
                        flags.append("--prepare-int8")
                if vocab:
                    extra.update(prepared_vocab_bytes=970 * 2**20)
                    flags.append("--prepare-vocab")
                self.assertEqual(wide.command(mode, arm), flags)
                self.assertEqual(
                    wide.expected(ref, mode, arm),
                    wide.expected(ref, mode, "wide") | extra,
                )
                self.assertRaises(ValueError, wide.resident_kernels, mode, "jobs")
                count = wide.expected_kernels("resident", mode, arm)
                self.assertEqual(
                    sum(v for k, v in count.items() if k.startswith("vocab")), 15
                )
                self.assertEqual(count["vocab_prepared_d128"], 15 * int(vocab))
                for side, n, raw in (
                    ("joint", 450, "z_panel_i8_quad_2048_128"),
                    ("query", 150, "panel_i8_query_2048_128"),
                    ("out", 600, "panel_i8_quad_4096_128"),
                ):
                    if mode == "bf16":
                        old, new = (
                            "bf16_" + side + "128",
                            "bf16_prepared_" + side + "128",
                        )
                    else:
                        old, new = raw, "i8_prepared_" + side + "128"
                    self.assertEqual(
                        (count[old], count[new]), (0, n) if attention else (n, 0)
                    )

    def test_panel_accounting(self):
        for arm in ("compact", "prepared"):
            self.assertEqual(
                wide.command("bf16", arm), ["--spark-1024", "bf16", "--bf16-panel", arm]
            )
            for fn in (wide.command, wide.job_kernels):
                self.assertRaises(ValueError, fn, "w3-shared", arm)
        for mode in wide.snapshot.PINS:
            for arm in wide.order("jobs", mode):
                hits = wide.panel_kernels(mode, arm)
                self.assertEqual(len(hits), 9)
                self.assertEqual(sum(hits.values()), 1200 if mode == "bf16" else 0)
                if mode == "bf16":
                    stem = "bf16_" + (
                        arm + "_" if arm in ("compact", "prepared") else ""
                    )
                    self.assertEqual(
                        [hits[stem + s + "128"] for s in ("joint", "query", "out")],
                        [450, 150, 600],
                    )

    def test_schedule(self):
        self.assertEqual(
            wide.order("jobs"),
            (
                "wide",
                "start",
                "jobs",
                "expert",
                "broad",
                "broad",
                "expert",
                "jobs",
                "start",
                "wide",
            ),
        )
        for mode in wide.snapshot.PINS:
            self.assertEqual(
                wide.command(mode, "jobs"),
                wide.command(mode, "wide") + ["--ranked-jobs"],
            )
            self.assertEqual(
                wide.command(mode, "expert"),
                wide.command(mode, "wide") + ["--expert-major"],
            )
            self.assertEqual(
                wide.command(mode, "broad"),
                wide.command(mode, "wide") + ["--expert-64"],
            )
            self.assertEqual(sum(wide.broad_kernels(mode, "expert").values()), 0)
            self.assertEqual(sum(wide.broad_kernels(mode, "broad").values()), 240)
            prefix = "capture_broad_" if mode == "bf16" else "w3_broad_tiles_"
            self.assertEqual(
                [wide.broad_kernels(mode, "broad")[prefix + s] for s in ("up", "down")],
                [120, 120],
            )
        a = wide.schedule("wide")
        b = wide.schedule("jobs")
        self.assertEqual((a["compact_wide"], b["compact_wide"]), (120, 0))
        self.assertEqual([b[f"rank_jobs_{n}"] for n in (256, 512, 1024)], [40] * 3)
        c = wide.schedule("expert")
        for i, counts in enumerate((a, b, c, wide.schedule("broad"))):
            self.assertEqual(
                [counts[f"broad_jobs_{n}"] for n in (256, 512, 1024)],
                [40 if i == 3 else 0] * 3,
            )
            self.assertEqual(
                [counts[f"expert_jobs_{n}"] for n in (256, 512, 1024)],
                [40 if i == 2 else 0] * 3,
            )
            self.assertEqual(sum(counts.values()), 120)
        self.assertEqual(sum(a.values()), sum(b.values()))
        self.assertRaises(ValueError, wide.schedule, "start")

    def test_start(self):
        self.assertEqual(wide.order("start"), ("wide", "start", "start", "wide"))
        for mode in wide.snapshot.PINS:
            self.assertEqual(
                wide.command(mode, "start"),
                wide.command(mode, "wide") + ["--fast-preflight"],
            )
        for arm, n in (("start", 1024), ("wide", 2112)):
            row = wide.expectations(arm) | {"ns": 11}
            self.assertEqual(row["comparisons"], 2112)
            self.assertEqual(row["status_reads"], n)
            self.assertEqual(row["forwards"], 24)
            self.assertEqual(
                row["bf16_logit_bytes"],
                248320
                * 2
                * sum(i * (i + 1) // 2 for i in (32, 32, 64, 64, 128, 256, 512, 1024)),
            )
            wide.check_start(row, arm, 12)
            for k in row:
                bad = row | {k: [] if k == "warmups" else 0}
                self.assertRaises(ValueError, wide.check_start, bad, arm, 12)
            self.assertRaises(ValueError, wide.check_start, row, arm, 11)
            self.assertRaises(
                ValueError,
                wide.check_start,
                row,
                "wide" if arm == "start" else "start",
                12,
            )

    def test_short(self):
        import hc_tail_run as blocks

        for mode in wide.snapshot.PINS:
            for k in wide.SHORT:
                self.assertEqual(wide.order(k), ("wide", k, k, "wide"))
                self.assertEqual(
                    wide.command(mode, k),
                    wide.command(mode, "wide") + ["--short-residual", k],
                )
                calls = blocks.dispatch(mode, k, 8)
                self.assertEqual(blocks.check_graphs(mode, k, calls), 8)
                self.assertEqual(
                    calls["short_residual_norm"], 0 if k == "mixer" else 632
                )
                self.assertEqual(calls["hc_tail_prepare"], 0 if k == "norm" else 640)
                self.assertRaises(
                    ValueError,
                    blocks.check_graphs,
                    mode,
                    k,
                    calls | {"hc_tail_exact": 2},
                )
                self.assertRaises(ValueError, blocks.check_graphs, mode, None, calls)
                self.assertRaises(
                    ValueError,
                    blocks.check_graphs,
                    mode,
                    k,
                    blocks.dispatch(mode, k, 7),
                )
        self.assertRaises(ValueError, wide.order, "invalid")
        self.assertRaises(ValueError, wide.command, "bf16", "invalid")

    def test_micro(self):
        import hc_tail_run as b

        mode = "w3-shared"
        matrix = [
            {
                "width": n,
                "words": n * 80 * (16384 + 2048 + 4),
                "calls": {k: b.micro_counts(mode, k) for k in "ABCD"},
                "order": b.ORDER,
                "input": f"{n:064x}",
                "result": f"{n + 8:064x}",
                "candidate": dict.fromkeys("BCD", f"{n + 8:064x}"),
                "device_us": [float(1 + "ABCD".index(k)) for k in b.ORDER],
            }
            for n in range(1, 9)
        ]
        result = b.compare([matrix, matrix], mode)
        self.assertEqual(
            result["workers"][0][0], {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
        )
        self.assertEqual(result["bf16_per_candidate"], 18436 * 80 * 36)
        self.assertRaises(ValueError, b.audit, matrix, "bf16")
        for key, value in (
            ("words", 0),
            ("device_us", [0.0] * 64),
            ("calls", {}),
            ("order", b.ORDER[::-1]),
            ("width", 2),
            ("input", "bad"),
            ("candidate", {}),
        ):
            other = deepcopy(matrix)
            other[0][key] = value
            self.assertRaises(ValueError, b.audit, other, mode)
        other = deepcopy(matrix)
        other[0]["input"] = "f" * 64
        self.assertRaises(ValueError, b.compare, [matrix, other], mode)

    def test_short_changes(self):
        for short in wide.SHORT:
            folder = wide.OUT.with_name("hf-short-" + short)
            if not (folder / "summary.json").is_file():
                continue
            for mode in wide.snapshot.PINS:
                original = wide.ev.read(folder / wide.filename(mode, 1))
                wide.audit(original, folder.parent, mode, 1, False, short)
                for key in ("captures", "command", "micro", "paths"):
                    rec = deepcopy(original)
                    rec[key] = [] if key in ("command", "micro") else {}
                    rec["verified"] = wide.ev.fingerprint(
                        {k: v for k, v in rec.items() if k != "verified"}
                    )
                    self.assertRaises(
                        ValueError,
                        wide.audit,
                        rec,
                        folder.parent,
                        mode,
                        1,
                        False,
                        short,
                    )

    def test_changes(self):
        # Unit tests above also run on branches before timing records exist.
        if not (wide.OUT / "summary.json").is_file():
            self.skipTest("Run after the eight real workers are recorded")
        for mode in wide.snapshot.PINS:
            original = wide.ev.read(wide.OUT / wide.filename(mode, 1))
            wide.audit(original, wide.OUT.parent, mode, 1, False)
            for path in (
                "hub/offline",
                "hub/revision",
                "command",
                "proof/conv/output",
                "proof/struct/logits",
                "proof/prose/cache",
                "cli/total_seconds",
                "cli/path",
                "cli/settings/linked_commit_plans",
                "source",
                "until_output_ns",
                "reserved",
                "timings",
                "paths/conv/largest",
            ):
                with self.subTest(mode=mode, path=path):
                    rec = deepcopy(original)
                    node = rec
                    *parts, last = path.split("/")
                    for part in parts:
                        node = node[part]
                    node[last] = [] if last in ("command", "timings") else 0
                    rec["verified"] = wide.ev.fingerprint(
                        {k: v for k, v in rec.items() if k != "verified"}
                    )
                    self.assertRaises(
                        ValueError, wide.audit, rec, wide.OUT.parent, mode, 1, False
                    )


if __name__ == "__main__":
    unittest.main()
