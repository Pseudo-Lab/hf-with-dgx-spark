"""Enforce graph counts, accepted lengths, timing and proposal history offline."""

import argparse
import contextlib
import io
import unittest
from copy import deepcopy

import linked_int8_check as c


def example():
    gold = {k: {"tokens": 129} for k in c.CASES}
    d = {}
    prior = {"verified_cases": {}}
    for method in c.METHODS:
        short = method == "series16"
        event = {
            "history": ("1" if short else "2") * 64,
            "widths": {"16": [8, 128]} if short else {"128": [1, 128]},
            "periodic": 0 if short else 1,
        }
        records = {
            k: {"proof": c.ev.fingerprint(gold[k]), "events": deepcopy(event)}
            for k in c.CASES
        }
        d[method] = {"capture": c.calls(method), "events": records}
        prior["verified_cases"][method] = {"struct": deepcopy(event)}
    return d, gold, prior


class TestLinkedPanel(unittest.TestCase):
    def test_full_vocabulary(self):
        data, gold, prior = example()
        trial = {"mixed32": data["mixed32"], "vocab32": deepcopy(data["mixed32"])}
        trace = c.calls("vocab32")
        trial["vocab32"]["capture"] = trace
        self.assertEqual([v["vocab4_d32"] for v in trace.values()], [1, 2, 4])
        self.assertEqual(
            c.config("vocab")["order"], ["mixed32", "vocab32", "vocab32", "mixed32"]
        )
        self.assertEqual(
            c.replay(trial, gold, prior, phase="vocab")["vocab32"]["series"]["panels"],
            4,
        )
        del trace["32"]["vocab4_d32"]
        with self.assertRaises(ValueError):
            c.replay(trial, gold, prior, phase="vocab")

    def test_all_intermediate_checkpoints(self):
        data, gold, prior = example()
        methods = {k: dict(data["mixed32"], capture=c.calls(k)) for k in c.CARRY}
        self.assertEqual(
            c.config(phase="carry")["order"], list(c.CARRY + c.CARRY[::-1])
        )
        quad = methods["carry_quad"]["capture"]
        self.assertEqual(quad["128"]["carry16"], 210)
        self.assertEqual(quad["128"]["z_panel_i8_quad_2048_128"], 30)
        self.assertNotIn("carry16", methods["quad"]["capture"]["128"])
        counts = methods["carry32"]["capture"]
        self.assertEqual([v["carry16"] for v in counts.values()], [30, 90, 210])
        self.assertEqual(
            c.replay(methods, gold, prior, phase="carry")["carry32"]["struct"][
                "linked"
            ],
            1,
        )
        counts["64"]["carry16"] -= 1
        with self.assertRaises(ValueError):
            c.replay(methods, gold, prior, phase="carry")

    def test_layouts(self):
        data, gold, prior = example()
        trials = {m: dict(data["mixed32"], capture=c.calls(m)) for m in c.LAYOUTS}
        self.assertEqual(
            c.replay(trials, gold, prior, phase="layouts")["quad"]["csv"]["panels"], 4
        )
        self.assertEqual(
            c.config(phase="layouts")["order"], list(c.LAYOUTS + c.LAYOUTS[::-1])
        )
        trials["quad"]["capture"]["128"] = trials["interleaved"]["capture"]["128"]
        with self.assertRaises(ValueError):
            c.replay(trials, gold, prior, phase="layouts")

    def test_counts(self):
        self.assertEqual(sum(sum(v.values()) for v in c.calls("mixed32").values()), 560)
        self.assertEqual(c.calls("panel32")["128"]["z_panel_i8_2048_32"], 120)
        self.assertEqual(c.replay(*example())["panel32"]["csv"]["panels"], 4)
        for bad in ("graph", "legacy", "cycle", "history", "signed"):
            d, proof, prior = example()
            if bad == "graph":
                del d["panel32"]["capture"]["64"]
            elif bad == "legacy":
                d["series16"]["events"]["struct"]["events"]["widths"] = {
                    "128": [1, 128]
                }
            elif bad == "cycle":
                d["periodic128"]["events"]["series"]["events"]["periodic"] = 2
            elif bad == "history":
                d["mixed32"]["events"]["korean"]["events"]["history"] = "0" * 64
            else:
                prior["verified_cases"]["periodic128"]["struct"]["history"] = "3" * 64
            with self.subTest(change=bad), self.assertRaises(ValueError):
                c.replay(d, proof, prior)

    def test_timer(self):
        t = {"first_ns": 10**9, "last_ns": 2 * 10**9, "total_ns": 4 * 10**9}
        self.assertEqual(c.timing(t, 301)["decode_tps"], 100)
        with self.assertRaises(ValueError):
            c.timing(t | {"last_ns": t["total_ns"] + 1}, 50)

    def test_prompt(self):
        self.assertEqual(set(c.local.TEXTS), set(c.INPUTS))
        for k, v in c.INPUTS.items():
            self.assertEqual(v["text"], c.ev.fingerprint(c.local.TEXTS[k]))
            c.ev.sha(v["input"])


class PairedQueries(unittest.TestCase):
    def test_partition(self):
        h = [[127, 127, 126, 126], [127, 127, 127, 126]]
        route = {"history": h, "cycles": [0, 1], "paired": [0]}
        events = {
            "history": c.ev.fingerprint([h, route["cycles"]]),
            "periodic": 2,
            "widths": {"128": [2, 255]},
        }
        self.assertEqual(
            c.routes(route, events, 6016, 256, cross=True),
            {"paired": 1, "original": 1, "pairs_calls": 80},
        )
        for override in (
            {"cycles": [1]},
            {"history": h[::-1]},
            {"paired": []},
            {"paired": [False]},
            {"paired": [1]},
            {"paired": [0, 1]},
        ):
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                c.routes(route | override, events, 6016, 256, cross=True)
        for start in (6017, 5889):
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                c.routes(route, events, start, 256, cross=True)
        self.assertEqual(
            c.routes(route | {"paired": [0, 1]}, events, 40, 256)["pairs_calls"], 160
        )

    def test_control(self):
        self.assertEqual(c.config(phase="qsa")["paired_limit"], 6144)
        self.assertEqual(c.calls("pair_quad")["64"]["paired_qsa"], 40)
        self.assertEqual(
            c.config(phase="qsa")["order"],
            ["carry_quad", "pair_quad", "pair_quad", "carry_quad"],
        )

    def test_head(self):
        old = c.calls("pair_quad")
        test = c.calls("head128")
        self.assertEqual(
            c.config(phase="head")["order"],
            ["pair_quad", "head128", "head128", "pair_quad"],
        )
        self.assertEqual(c.config(phase="head")["paired_limit"], 6144)
        self.assertEqual(c.REPLAY["head128"], "periodic128")
        self.assertEqual(test["32"], old["32"])
        self.assertEqual(test["64"], old["64"])
        self.assertEqual(test["128"].pop("vocab4_d128"), 1)
        self.assertEqual(old["128"].pop("vocab4_d32"), 4)
        self.assertEqual(old, test)

    def test_selection(self):
        p = argparse.ArgumentParser()
        c.arguments(p)
        self.assertEqual(p.parse_args([]).phase, "int8")
        for name in c.PHASES:
            if name == "int8":
                continue
            self.assertEqual(p.parse_args(["--" + name]).phase, name)
            other = "head" if name != "head" else "qsa"
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                p.parse_args(["--" + name, "--" + other])
        for bad in (True, "wide", "", None):
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                c.config(bad)

    def test_shared(self):
        self.assertEqual(c.config("shared")["order"], list(c.SHARED + c.SHARED[::-1]))
        self.assertEqual(c.config("shared")["paired_limit"], 6144)
        self.assertIn("src/tile_vectors.rs", c.sources("shared"))
        self.assertEqual(c.sources("head"), c.SOURCES)
        for layout in c.SHARED[1:]:
            baseline = "head128" if layout == "head_shared" else "column"
            x = c.calls(layout)
            for n in ("32", "64", "128"):
                row = x[n].copy()
                self.assertEqual(row.pop("linked_gate"), 40)
                self.assertEqual(row.pop("linked_down"), 40)
                if n == "128" and layout == "reuse":
                    row["w3_column_tiles_up"] = row.pop("w3_reuse_tiles_up")
                self.assertEqual(row, c.calls(baseline)[n])
                self.assertIn(layout, c.PAIRED)
                self.assertEqual(c.REPLAY[layout], "periodic128")

    def test_indexed(self):
        self.assertEqual(
            c.config("indexed")["order"], list(c.INDEXED + c.INDEXED[::-1])
        )
        self.assertEqual(c.calls("pointer"), c.calls("column"))
        one = c.calls("column32")
        self.assertEqual(one["128"].pop("vocab4_d32"), 4)
        two = c.calls("column")
        self.assertEqual(two["128"].pop("vocab4_d128"), 1)
        self.assertEqual(one, two)
        self.assertEqual(c.calls("column32")["32"]["w3_column_tiles_up"], 40)
        self.assertTrue(all(k in c.PAIRED for k in c.INDEXED))
        for name in ("src/rows.rs", "torch-ext/gb10_qwen4_lowbit/device.ptx"):
            self.assertIn(name, c.sources("indexed"))
        self.assertNotIn("src/rows.rs", c.sources("shared"))

    def test_rows(self):
        methods = ("shared", "rope", "fused", "compact_fused", "bands")
        self.assertEqual(c.config("rows")["order"], list(methods + methods[::-1]))
        for mode in methods:
            trace = c.calls(mode)
            for w in c.WIDTHS:
                row = trace[str(w)]
                self.assertEqual(row.get("linked_positions", 0), int(mode != "shared"))
                self.assertEqual(
                    row.get("linked_norm", 0), 79 if mode in methods[2:] else 0
                )
                self.assertEqual(
                    row.get("compact_qsa", 0),
                    10 * w // 16 if mode in methods[3:] else 0,
                )
                for extra in ("band4", "band8"):
                    self.assertEqual(
                        row.get(extra, 0), 80 if w == 128 and mode == "bands" else 0
                    )

    def test_bands(self):
        h = [[127, 127, 127, 126]] * 80
        groups = [
            [i, 128 * i, k]
            for i, k in enumerate([16] * 20 + [8] * 24 + [4] * 28 + [2] * 8)
        ]
        route = {
            "history": h,
            "cycles": list(range(80)),
            "paired": list(range(20)),
            "groups": groups,
        }
        events = {
            "history": c.ev.fingerprint([h, route["cycles"]]),
            "periodic": 80,
            "widths": {"128": [80, 10240]},
        }

        def check(obj):
            return c.routes(obj, events, 0, 10241, cross=True, bands=True)

        self.assertEqual(
            check(route),
            {
                "paired": 20,
                "original": 8,
                "pairs_calls": 1600,
                "groups128": {"16": 20, "8": 24, "4": 28, "2": 8},
            },
        )
        for i in (0, 19, 20, 43, 44, 71, 72, 79):
            for field in range(3):
                bad = deepcopy(route)
                bad["groups"][i][field] += 1
                with self.assertRaises(ValueError):
                    check(bad)
        for wrong in (groups[1:], groups[::-1], groups + groups[:1]):
            with self.assertRaises(ValueError):
                check(route | {"groups": wrong})
        with self.assertRaises(ValueError):
            check(route | {"paired": list(range(48))})

    def test_experts(self):
        self.assertEqual(
            c.config("experts")["order"], list(c.EXPERTS + c.EXPERTS[::-1])
        )
        for layout in c.EXPERTS[1:]:
            trace = c.calls(layout)
            self.assertNotIn("compact_tiles", trace["32"])
            for n in ("64", "128"):
                self.assertEqual(trace[n]["compact_tiles"], 40)
            self.assertEqual(trace["128"]["vocab4_d128"], 1)
            self.assertEqual(trace["64"]["paired_qsa"], 40)
            for row in trace.values():
                self.assertEqual(
                    row.get("gather_tile_vectors", 0), 0 if layout == "compact" else 40
                )
                self.assertEqual(
                    sum(v for k, v in row.items() if k.startswith("w3")), 80
                )
                self.assertEqual(
                    sum(v for k, v in row.items() if k.startswith("vocab")),
                    1 if row is not trace["64"] else 2,
                )


if __name__ == "__main__":
    unittest.main()
