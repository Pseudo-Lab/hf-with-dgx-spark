"""Require every request, panel, state commit and timing interval at C128."""

import unittest

import queue128_check as q


class LargeQueue(unittest.TestCase):
    def test_capture(self):
        p = {"panels": "both", "state": "p4w16"}
        v = {
            "calls": q.calls(p),
            "expert_grid": q.expert_grid(p),
            "delta_grid": {"batch_delta16": 480},
            "extra_bytes": 383385604,
            "state": "p4w16",
            "setup_ns": 1,
        }
        self.assertEqual(v["calls"].count("compact_tiles"), 40)
        self.assertEqual(v["calls"].count("z_panel_i8_paired_2048_32"), 120)
        self.assertEqual(v["calls"].count("mixer_i8_down128"), 81)
        self.assertEqual(
            v["expert_grid"],
            [
                ["w3_planar_tiles_up", 8, 280, 256],
                ["w3_planar_tiles_down", 16, 280, 256],
            ]
            * 40,
        )
        q.arm(v, p)
        for k, bad in [
            ("extra_bytes", 0),
            ("setup_ns", True),
            ("delta_grid", {"batch_delta16": 120}),
            ("expert_grid", []),
            ("calls", v["calls"][1:]),
        ]:
            with self.assertRaises(ValueError):
                q.arm(v | {k: bad}, p)

    def test_vector_tile_capture(self):
        for tag, p in q.vector_profiles().items():
            use = tag == q.ab.TUNED
            gather = (
                ["gather_tile_vectors", 1024, 1, 32, 4]
                if use
                else ["gather_tiles", 1024, 1, 32, 2]
            )
            v = {
                "state": "p8w16",
                "setup_ns": 1,
                "calls": q.calls(p),
                "expert_grid": q.expert_grid(p),
                "extra_bytes": 4 + 128 * 30 * 7 * 32 * 260 * 4,
                "delta_grid": {"batch_delta16_l8": 480},
                "gather_grid": [gather] * 40,
                "vocab_grid": [["vocab4_d32", 320, 97, 32, 6]] * 4,
            }
            self.assertEqual(v["calls"].count("w3_vector_tiles_down"), 40 if use else 0)
            self.assertEqual(
                v["expert_grid"][0],
                ["w3_vector_tiles_up", 16, 280, 128]
                if use
                else ["w3_planar_tiles_up", 8, 280, 256],
            )
            q.arm(v, p)
            for k in ("vocab_grid", "gather_grid", "expert_grid", "calls"):
                with self.assertRaises(ValueError):
                    q.arm(v | {k: v[k][1:]}, p)
            with self.assertRaises(ValueError):
                q.arm(v, p | {"vector_tiles": not use})

    def test_grouped_slots(self):
        for name, profile in q.grouped_profiles().items():
            grouped = name == q.ab.TUNED
            n = 32 if grouped else 8
            row = {
                "qsa_slots": [
                    [i, j, n] for i in range(3, 40, 4) for j in range(0, 128, n)
                ],
                "value_grid": [["group_value", 4, 32, 2, 64, 6]] * 40
                if grouped
                else [],
            }
            q.attention(row, grouped)
            self.assertEqual(
                q.matrix(profile)[0],
                {"batch_delta16_e8" if grouped else "batch_delta16_l8": 480},
            )
            with self.assertRaises(ValueError):
                q.attention(row, not grouped)
            with self.assertRaises(ValueError):
                q.attention(
                    dict(row, value_grid=row["value_grid"] + [row["qsa_slots"][0]]),
                    grouped,
                )
            row["qsa_slots"][-1][1] = 0
            with self.assertRaises(ValueError):
                q.attention(row, grouped)

    def test_quad(self):
        for k, profile in q.quad_profiles().items():
            quad = k == q.ab.TUNED
            grids = q.panel_launches(True, quad)
            calls = [s for s in q.calls(profile) if "panel_i8" in s]
            self.assertEqual(len(calls), 80)
            for i, (name, (fn, blocks, y, threads, n)) in enumerate(
                zip(calls, grids, strict=True)
            ):
                self.assertEqual(name.removeprefix("z_"), fn)
                self.assertEqual((y, n), (1, 6))
                joint = i % 2 == 0 and i % 8 != 6
                self.assertEqual(joint, name.startswith("z_"))
                rows = 12288 if joint else 2048 if i % 2 else 8192
                outputs_per_warp = 8 if quad else 4
                stripes = 4 if not quad or joint else 8
                self.assertEqual(
                    outputs_per_warp * (threads // 32) * blocks, rows * stripes
                )
            striped = profile["striped"]
            op = "batch_delta4_e8" if striped else "batch_delta16_e8"
            state = [
                [op, 128 if striped else 32, 8, 1, 128 if striped else 512, 9]
            ] * 480
            row = {"state_blocks": state, "panels": grids}
            for change in (
                {"quad": int(quad)},
                {"quad": not quad},
                {"striped": not striped},
                {"interleaved": False},
            ):
                with self.assertRaises(ValueError):
                    q.arm(row, profile | change)
            for invalid in (
                grids[::-1],
                grids[1:],
                grids + grids,
                q.panel_launches(True, not quad),
            ):
                with self.assertRaises(ValueError):
                    q.arm(row | {"panels": invalid}, profile)

    def test_striped(self):
        for key, profile in q.striped_profiles().items():
            striped = key == q.ab.TUNED
            name = "batch_delta4_e8" if striped else "batch_delta16_e8"
            self.assertEqual(
                q.matrix(profile), ({name: 480}, 4 + 128 * 30 * 7 * 32 * 260 * 4)
            )
            self.assertEqual(
                q.calls(profile), q.calls(q.interleaved_profiles()[q.ab.TUNED])
            )
            grid = [
                [name, 128 if striped else 32, 8, 1, 128 if striped else 512, 9]
            ] * 480
            for invalid in (
                [],
                grid[:-1],
                grid + grid,
                [[name, 32, 32, 1, 128, 9]] * 480,
            ):
                with self.assertRaises(ValueError):
                    q.arm({"state_blocks": invalid}, profile)
            for change in (
                {"striped": int(striped)},
                {"state": "p4w16"},
                {"interleaved": False},
            ):
                with self.assertRaises(ValueError):
                    q.arm({"state_blocks": grid}, profile | change)

    def test_four_panels(self):
        for key, profile in q.interleaved_profiles().items():
            shared = key == q.ab.TUNED
            count = 1 if shared else 4
            width = 128 if shared else 32
            calls = [s for s in q.calls(profile) if "panel_i8" in s]
            self.assertEqual(
                calls,
                [
                    name
                    for i in range(40)
                    for _ in range(count)
                    for name in (
                        ("" if i % 4 == 3 else "z_") + f"panel_i8_mixed_2048_{width}",
                        f"panel_i8_mixed_4096_{width}",
                    )
                ],
            )
            grids = q.panel_launches(shared)
            self.assertEqual(len(calls), len(grids))
            for name, (kernel, blocks, rows, threads, n) in zip(
                calls, grids, strict=True
            ):
                self.assertEqual(name.removeprefix("z_"), kernel)
                m = (
                    12288
                    if name.startswith("z_")
                    else (2048 if "4096_" in name else 8192)
                )
                self.assertEqual(
                    (blocks * threads // 32 * 4, rows, n), (m * (width // 32), 1, 6)
                )
            for bad in (
                grids[:1],
                grids[::-1],
                grids[2:] + grids[:2],
                q.panel_launches(not shared),
            ):
                with self.assertRaises(ValueError):
                    q.arm({"panels": bad}, profile)
            with self.assertRaises(ValueError):
                q.arm({"panels": grids}, profile | {"interleaved": int(shared)})

    def test_wide_fusion(self):
        for name, profile in q.wave_profiles().items():
            active = name == q.ab.TUNED
            item = ["residual_decode", 512, 1, 128, 6]
            grid = [
                item,
                ["ple_independent_ids", 128, 1, 16, 6],
                ["ple_independent_filter", 4096, 1, 256, 7],
            ] + [item] * 78
            v = {
                "state": "p8w16",
                "setup_ns": 1,
                "calls": q.calls(profile),
                "expert_grid": q.expert_grid(profile),
                "extra_bytes": 4 + 128 * 30 * 7 * 32 * 260 * 4,
                "delta_grid": {"batch_delta16_l8": 480},
                "gather_grid": [["gather_tile_vectors", 1024, 1, 32, 4]] * 40,
                "vocab_grid": [["vocab4_d32", 320, 97, 32, 6]] * 4,
                "group_grid": grid if active else [],
            }
            self.assertEqual(
                v["calls"].count("z_panel_i8_mixed_2048_32"), 120 if active else 0
            )
            q.arm(v, profile)
            for wrong in (grid[1:] + grid[:1], grid[:-1], grid + [item]):
                with self.assertRaises(ValueError):
                    q.arm(v | {"group_grid": wrong}, profile)
            with self.assertRaises(ValueError):
                q.arm(v, profile | {"wave": "unknown"})

    def test_joined(self):
        import prefill_join_check

        rows = [{"tokens": 512, "output": str(i)} for i in range(128)]
        profiles = q.joined_profiles()
        self.assertEqual(q.prompt_group(profiles), {q.ab.BASE: 8, q.ab.TUNED: 16})
        for name, profile in profiles.items():
            active = name == q.ab.TUNED
            n = 8 if active else 16
            proof = {
                "results": rows,
                "schedule": [[j, 0, 511] for j in range(128)],
                "heads": n,
                "plans": 40 * n,
                "stored_logits": 0,
                "prompts": prefill_join_check.expected("cut16" if active else "base8"),
            }
            q.proof(proof, rows, profile)
            for key, value in proof["prompts"].items():
                with self.assertRaises(ValueError):
                    q.proof(
                        dict(proof, prompts=proof["prompts"] | {key: value + 1}),
                        rows,
                        profile,
                    )
            with self.assertRaises(ValueError):
                q.proof(dict(proof, heads=n * 2, plans=n * 80), rows, profile)
            with self.assertRaises(ValueError):
                q.arm({}, profile | {"join": 8})
        self.assertIn("prefill_join_check.py", q.sources(profiles))

    def test_coverage(self):
        rows = [{"tokens": 512, "output": str(i)} for i in range(128)]
        proof = {
            "results": rows,
            "schedule": [[j, 0, 511] for j in range(128)],
            "heads": 16,
            "plans": 640,
            "stored_logits": 0,
        }
        q.proof(proof, rows)
        for k, bad in [
            ("stored_logits", 1),
            ("results", rows[:64]),
            ("schedule", []),
            ("plans", 0),
        ]:
            with self.assertRaises(ValueError):
                q.proof(proof | {k: bad}, rows)
        run = {
            "steps": 511,
            "ns": 10**11,
            "events": [
                dict(
                    row,
                    slot=i,
                    first_step=0,
                    last_step=511,
                    start_ns=0,
                    first_ns=10**10,
                    last_ns=10**11,
                )
                for i, row in enumerate(rows)
            ],
        }
        trials = [{"layout": k, "waves": [run]} for k in q.ab.ORDER]
        v = q.timings(trials, rows)
        self.assertAlmostEqual(v["base"]["tps"], 65536 / 100)
        self.assertAlmostEqual(v["routes"]["decode_tps"], 65408 / 90)
        run["events"][-1]["output"] = "missing"
        with self.assertRaises(ValueError):
            q.timings(trials, rows)


if __name__ == "__main__":
    unittest.main()
