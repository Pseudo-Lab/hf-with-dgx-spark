"""Reject wrong coefficient bytes, hidden extra tables and asymmetric prompt clocks."""

import copy
import unittest
from collections import Counter

import gate_cohort_check as c


class Timing(unittest.TestCase):
    def test_cli_revisions(self):
        old = dict.fromkeys(c.previous.SOURCE, "b" * 64)
        new = dict.fromkeys(c.SOURCE, "b" * 64)
        old["generate.py"], new["generate.py"] = c.GENERATE
        c.check_sources(new, old)
        for which in (old, new):
            for key in ("generate.py", "dgpp_http_run.py"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    c.check_sources(
                        new | {key: "a" * 64} if which is new else new,
                        old | {key: "a" * 64} if which is old else old,
                    )
        with self.assertRaises(ValueError):
            c.check_sources(new, {})

    def test_geometry(self):
        for width in (4, 8):
            for k in c.PATHS:
                m = k + str(width)
                arg = None if k == "native" else k
                self.assertEqual(c.plan("ring-mid", m), (width, "flat", arg))
                self.assertEqual(c.plan("lossless-plus", m), (width, "bf16-flat", arg))
                self.assertEqual(c.jobs(m)["prompt_flat"], 30 * 8 // width)
                self.assertNotIn("prompt_rows", c.jobs(m))
                if arg:
                    self.assertEqual(c.jobs(m)["prompt_" + k], 30 * 8 // width)
        for mode in ("flat16", "gate2", "decay16"):
            with self.assertRaises(ValueError):
                c.plan("lossless-plus", mode)
        self.assertEqual(c.table_bytes("decay"), 39321600 + 131072)
        self.assertEqual(c.table_bytes("rates"), 240 * 1024 * 1024 + 131072)

    def test_proof(self):
        anchors = {}
        rows = [
            {"layer": i, "tokens": 485, "decay": "a" * 64, "beta": "b" * 64}
            for i in range(40)
            if i % 4 != 3
        ]
        c.proof(rows, "native8", 0, anchors)
        for field, v in (
            ("tokens", 484),
            ("decay", "d" * 64),
            ("layer", 4),
            ("beta", "1" * 64),
        ):
            wrong = copy.deepcopy(rows)
            wrong[0][field] = v
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.proof(wrong, "decay8", 0, anchors)
        with self.assertRaises(ValueError):
            c.proof(rows[:-1], "rates8", 0, anchors)

    def test_clock(self):
        pairs = c.order()
        self.assertEqual(len(pairs), 128)
        for j in range(4):
            counts = Counter(pairs[j::4])
            self.assertEqual(set(counts.values()), {2})
            self.assertEqual(len(counts), 16)
        for phase in c.PHASES:
            rows = []
            for mode, idx in pairs:
                x = 2 if mode.startswith("native") else 1
                stats = (
                    {"ms": [x] * (30 * 8 // int(mode[-1]))}
                    if phase == "gates"
                    else {"ns": x * 10**6}
                )
                rows.append({"mode": mode, "order": idx, **stats})
            result = c.times(rows, phase)
            for width in ("4", "8"):
                for key in c.PATHS:
                    self.assertEqual(
                        result[width][key]["pooled_speed"],
                        1.0 if key == "native" else 2.0,
                    )
                    self.assertEqual(
                        result[width][key]["wins"], 0 if key == "native" else 16
                    )
            with self.assertRaises(ValueError):
                c.times(rows[:-1], phase)
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                c.times(rows, phase)
            rows[0], rows[1] = rows[1], rows[0]
            if phase == "gates":
                rows[0]["ms"].pop()
            else:
                rows[0]["ns"] = False
            with self.assertRaises(ValueError):
                c.times(rows, phase)


if __name__ == "__main__":
    unittest.main()
