"""Make the 128-request audit reject partial coverage or changing clocks."""

import unittest

import lossless128_check as v


class Audit(unittest.TestCase):
    def setUp(self):
        self.fixed = [{"prompt": 130, "output_sha256": str(i)} for i in range(128)]
        self.row = {
            "step": 0,
            "setup_ns": 10,
            "proof": v.ev.fingerprint(self.fixed),
            "head": "d32",
            "period": 8,
            "vocab_grid": [["vocab12_d32", 80, 97, 256]] * 4,
            "delta_grid": {"batch_delta16_l8": 480},
            "pending": 4 + 7 * 128 * 30 * 32 * 260 * 4,
            "experts": ["capture_tiled_up", "capture_tiled_down"] * 40,
            "panels": (["panel_joint"] * 12 + ["panel_query"] * 4) * 10,
            "mixers": ["mixer_down128", "mixer_up64"] * 81,
            "allocated": 1,
            "reserved": 2,
            "screened": 0,
            "plans": 16 * 40,
            "timed": {
                "requests": list(range(128)),
                "count": 64,
                "ttft_ms": 20.0,
                "decode_ms": 80.0,
                "total_ms": 101.0,
                "output_sha256": [str(i) for i in range(128)],
            },
        }

    def test_capture(self):
        v.audit_graph(self.row, "d32", 8)
        for k, bad in [
            ("head", "d16"),
            ("period", 4),
            ("vocab_grid", v.grid("d16")),
            ("delta_grid", {"batch_delta16": 480}),
            ("experts", []),
            ("pending", 4),
            ("mixers", []),
            ("panels", []),
        ]:
            with self.assertRaises(ValueError):
                v.audit_graph({**self.row, k: bad}, "d32", 8)

    def test_proof(self):
        v.trial(self.row, "d32", 8, 0, self.fixed)
        for k, bad in [
            ("setup_ns", 0),
            ("proof", "x"),
            ("plans", 0),
            ("screened", 1),
            ("allocated", 3),
            ("timed", dict(self.row["timed"], total_ms=90)),
            ("timed", dict(self.row["timed"], output_sha256=["x"] * 128)),
        ]:
            with self.assertRaises(ValueError):
                v.trial({**self.row, k: bad}, "d32", 8, 0, self.fixed)
        with self.assertRaises(ValueError):
            v.trial(dict(self.row, step=4), "d32", 8, 4, self.fixed)

    def test_binding(self):
        for head in v.WIDE:
            sha = v.AFTER if head == "exchange2" else v.BEFORE
            row = {
                **self.row,
                "head": head,
                "vocab_grid": v.grid(head),
                "vocab_ptx": [sha] * 4,
            }
            v.audit_graph(row, head, 8)
            with self.assertRaises(ValueError):
                v.audit_graph({**row, "vocab_ptx": [sha] * 3}, head, 8)
            with self.assertRaises(ValueError):
                other = "old8" if head != "old8" else "old2"
                v.audit_graph({**row, "vocab_grid": v.grid(other)}, head, 8)
        v.audit_graph(
            {
                **self.row,
                "vocab_ptx": [v.AFTER] * 4,
                "vocab_grid": v.grid("d32", current=True),
            },
            "d32",
            8,
        )

    def test_admissions(self):
        self.assertEqual(
            v.order("admit"),
            (
                ("plain8", 8),
                ("join8", 8),
                ("join16", 8),
                ("join16", 8),
                ("join8", 8),
                ("plain8", 8),
            ),
        )
        fixed = [dict(r, prompt=128) for r in self.fixed]
        row = dict(
            self.row,
            head="join16",
            plans=320,
            groups=[16] * 8,
            proof=v.ev.fingerprint(fixed),
            joined=dict(zip(v.EVENTS, (320, 240, 240), strict=True)),
            vocab_ptx=[v.ADMIT] * 4,
            vocab_grid=v.grid("join16"),
        )
        v.trial(row, "join16", 8, 0, fixed)
        for k, bad in (
            ("plans", 640),
            ("groups", [8] * 16),
            ("vocab_ptx", [v.AFTER] * 4),
            ("joined", row["joined"] | {"prompt_cut": 230}),
        ):
            with self.assertRaises(ValueError):
                v.trial(dict(row, **{k: bad}), "join16", 8, 0, fixed)

    def test_projection(self):
        d = {
            "fixture": v.FIXTURE,
            "elements": 64 * v.ev.V,
            "outputs": dict.fromkeys(v.WIDE, v.FIXTURE["reference"]),
            "grids": {name: v.grid(name)[:2] for name in v.WIDE},
            "events": [[k, 3000] for k in (v.WIDE + v.WIDE[::-1]) * 6],
        }
        self.assertEqual(v.micro(d)["old2"], 0.003)
        with self.assertRaises(ValueError):
            v.micro({**d, "events": d["events"][:-1]})
        d["outputs"]["old2"] = "a" * 64
        with self.assertRaises(ValueError):
            v.micro(d)

    def test_ptx(self):
        from pathlib import Path

        import check_ptx

        text = (
            Path(v.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
        ).read_text()
        check_ptx.screen_ptx(text)
        marker = ".visible .entry vocab12_d32("
        header, body = text.split(marker, 1)
        for a, b in (
            ("recv,send,8,31", "recv,send,16,31"),
            ("fma.rn.f32.bf16", "fma.rn.ftz.f32.bf16"),
        ):
            with self.assertRaises(ValueError):
                check_ptx.screen_ptx(header + marker + body.replace(a, b, 1))

    def test_ratios(self):
        for mode in ("screen", "full", "exchange"):
            seq = v.order(mode)
            self.assertEqual(seq, seq[::-1])
            rows = [
                dict(self.row, timed=dict(self.row["timed"], total_ms=t))
                for t in (200, 180, 160, 140, 150, 160)
            ]
            scores = v.summarize(mode, rows)
            self.assertEqual(scores["tokens_per_pass"], 8192)
            self.assertEqual(scores["full_logits"], 6 * 8192 * 248320)
            ratios = list(scores["ratios"].values())
            self.assertEqual(ratios[1]["total"], 1.2)
            self.assertEqual(ratios[1]["pairs"], [200 / 160, 160 / 140])


if __name__ == "__main__":
    unittest.main()
