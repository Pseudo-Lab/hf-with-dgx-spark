"""Selection never reads held-back timings and must validate joint paths."""

import copy
import itertools
import unittest

import check_hf_combined as trial
import check_hf_wide as w


def sample():
    data = {}
    for family, rev in trial.PINS.items():
        profiles = {}
        for mode in w.snapshot.PINS:
            rows = []
            for i, arm in enumerate(w.order(family, mode)):
                row = {
                    "index": i,
                    "arm": arm,
                    "to_output_s": 40 if arm == "start" else 45,
                    "all_tps": 100,
                    "conv_tps": 100,
                    "prose_tps": 100,
                    "struct_tps": 100,
                }
                if arm in ("jobs", "expert", "compact"):
                    row["struct_tps"] = 102
                if arm == "broad":
                    row.update(struct_tps=110, conv_tps=95)
                if arm == "vectors":
                    row.update(struct_tps=104)
                if arm == "keep-both":
                    row.update(struct_tps=106)
                rows.append(row)
            profiles[mode] = {"rows": rows}
        data[family] = {"revision": rev, "profiles": profiles}
    return data


class Selection(unittest.TestCase):
    def test_status_reads(self):
        sizes = [sum(n >= i for n in w.START_WIDTHS) for i in range(1, 1025)]
        self.assertEqual(sum(sizes), sum(w.START_WIDTHS))
        for mode in ("bf16", "w3-shared"):
            for start, jobs, layout in itertools.product(
                ("wide", "start"), ("wide", "broad"), ("wide", "keep-both")
            ):
                rule = w.Choice(start, jobs, layout)
                both = w.Combination(rule, rule)
                counts = sizes if start == "start" else [1] * sum(sizes)
                for arm in (start, "combined"):
                    cmd = w.command(mode, arm, both)
                    self.assertEqual(w.expected_reads(cmd, sizes), counts)
                self.assertEqual(
                    w.expected_reads(w.command(mode, "wide", both), sizes),
                    [1] * sum(sizes),
                )

    def test_held_back(self):
        src = sample()
        expected = trial.selection(src)
        alt = copy.deepcopy(src)
        for val in alt.values():
            for table in val["profiles"].values():
                table["combined"] = {"struct_tps": 77}
        self.assertEqual(
            trial.combination(trial.selection(alt)), trial.combination(expected)
        )
        self.assertNotEqual(trial.selection(alt)["input"], expected["input"])
        combo = trial.combination(expected)
        self.assertEqual(combo.bf16, w.Choice("start", "vectors", "keep-both"))
        self.assertEqual(combo.w3, w.Choice("start", "jobs", "keep-both"))
        self.assertEqual(
            w.command("bf16", "combined", combo),
            [
                "--spark-1024",
                "bf16",
                "--fast-preflight",
                "--bf16-tile-vectors",
                "--bf16-panel",
                "prepared",
                "--prepare-vocab",
            ],
        )
        self.assertEqual(w.order(combo, "bf16"), trial.ARMS)

    def test_mixed_direction_and_guard(self):
        src = sample()
        left = src["jobs"]["profiles"]["w3-shared"]["rows"]
        left[2]["struct_tps"] = 99
        left[3]["struct_tps"] = 100.3
        left[-4]["struct_tps"] = 100.3
        left[1]["to_output_s"] = 45
        spec = trial.combination(trial.selection(src))
        self.assertEqual(spec.w3, w.Choice("wide", "wide", "keep-both"))
        left[3]["struct_tps"] = 105
        self.assertEqual(trial.combination(trial.selection(src)).w3.jobs, "expert")

    def test_ratio_of_pooled_times(self):
        data = sample()["jobs"]
        rows = data["profiles"]["bf16"]["rows"]
        rows[0]["struct_tps"] = 60
        rows[-1]["struct_tps"] = 120
        rows[1]["struct_tps"] = rows[-2]["struct_tps"] = 100
        r = trial.compare(data, "bf16", "start")["struct"]
        self.assertAlmostEqual(r["ratio"], 1.25)
        self.assertAlmostEqual(r["paired"][1], 100 / 120)

    def test_reject_changed_input(self):
        for k, v in (
            ("index", -1),
            ("arm", "wide"),
            ("prose_tps", float("nan")),
            ("to_output_s", 0),
        ):
            src = sample()
            src["jobs"]["profiles"]["w3-shared"]["rows"][2][k] = v
            with self.assertRaises(ValueError):
                trial.selection(src)
        src = sample()
        src["resident"]["revision"] = "0" * 40
        with self.assertRaises(ValueError):
            trial.selection(src)

    def test_all_policies(self):
        count = 0
        plan = trial.combination(trial.selection(sample()))
        for mode in w.snapshot.PINS:
            ref = w.spark.gold(w.OUT.parent, mode)
            for first, jobs, layout in itertools.product(
                *(["wide", *(k for _, k in v)] for v in trial.candidates(mode).values())
            ):
                choice = w.Choice(first, jobs, layout)
                combo = plan._replace(**{"bf16" if mode == "bf16" else "w3": choice})
                args = w.command(mode, "combined", combo)
                self.assertEqual(args.count("--spark-1024"), 1)
                self.assertEqual(
                    args.count("--prepare-vocab"),
                    int(layout in ("keep-vocab", "keep-both")),
                )
                self.assertEqual(args.count("--fast-preflight"), int(first == "start"))
                expect = w.expected(ref, mode, "combined", combo)
                self.assertEqual(expect.get("fast_preflight", False), first == "start")
                self.assertEqual(
                    w.expected_kernels(combo, mode, "wide"),
                    w.resident_kernels(mode, "wide"),
                )
                calls = w.expected_kernels(combo, mode, "combined")
                self.assertEqual(
                    calls["vocab_prepared_d128"], 15 if "--prepare-vocab" in args else 0
                )
                self.assertEqual(calls["compact_wide"], 120 if jobs == "wide" else 0)
                self.assertEqual(
                    calls["capture_vector_tiled_up"], 120 if jobs == "vectors" else 0
                )
                self.assertEqual(calls["broad_jobs_256"], 40 if jobs == "broad" else 0)
                if mode == "bf16":
                    kind = (
                        "prepared"
                        if layout in ("keep-attention", "keep-both")
                        else "compact"
                        if layout == "compact"
                        else "standard"
                    )
                    self.assertEqual(expect.get("bf16_panel", "standard"), kind)
                    label = (
                        "bf16_"
                        + ("" if kind == "standard" else kind + "_")
                        + "joint128"
                    )
                    self.assertEqual(calls[label], 450)
                else:
                    self.assertEqual(
                        calls["i8_prepared_out128"],
                        600 if "--prepare-int8" in args else 0,
                    )
                count += 1
        self.assertEqual(count, 82)

    def test_precision(self):
        for bad in (
            ("wide", "vectors", "wide"),
            ("wide", "jobs", "compact"),
            ("start", "compact", "wide"),
        ):
            with self.assertRaises(ValueError):
                w.Choice(*bad).check("w3-shared")
        with self.assertRaises(ValueError):
            w.command("bf16", "combined")


if __name__ == "__main__":
    unittest.main()
