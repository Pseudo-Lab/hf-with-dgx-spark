"""Negative checks for the matched BF16 page experiment (stdlib only)."""

import unittest

import graph_grams_check as g


def counters(**kw):
    return (
        dict.fromkeys(
            (
                "lookups",
                "requests",
                "pages",
                "accepted",
                "partial_or_failed",
                "major",
                "read_bytes",
            ),
            0,
        )
        | kw
    )


class TestGraphReads(unittest.TestCase):
    def test_telemetry(self):
        g.telemetry(counters(major=98), None)
        ok = counters(lookups=3, requests=2, pages=60, accepted=60)
        g.telemetry(ok, "recent")
        g.telemetry(ok | {"accepted": 32, "partial_or_failed": 1}, "recent")
        g.telemetry(ok | {"accepted": 0, "partial_or_failed": 2}, "recent")
        for overrides in (
            {"lookups": 1},
            {"accepted": 61},
            {"major": -1},
            {"accepted": 32},
            {"pages": 1025},
            {"extra": 0},
            {"requests": True},
            {"partial_or_failed": 1},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                g.telemetry(ok | overrides, "recent")
        with self.assertRaises(ValueError):
            g.telemetry(ok, None)
        with self.assertRaises(ValueError):
            g.telemetry(counters(), "recent")

    def test_schedule(self):
        ref = g.profiles.gold(g.ROOT.parent, "bf16")
        key = "struct"
        gold = ref["proof"][key]
        trace = ref["route"][key]
        old = ref["checks"]["paired"]["events"][key]
        row = old | {
            "output": gold["output"],
            "cache": g.ev.fingerprint(gold["cache"]),
            "case": key,
            "io": counters(),
            "paired": [],
            "groups": [],
            "first_ns": 1,
            "last_ns": 10,
            "total_ns": 12,
        }
        pos = 98
        for i, (_, verified, matched, _) in enumerate(trace["history"]):
            if verified == 127:
                group = 16 if pos <= 2432 else 8 if pos <= 5504 else 4
                row["groups"].append([i, pos, group])
                if group == 16:
                    row["paired"].append(i)
            pos += 1 + matched
        result = g.verify_row(row, key, gold, ref, None)
        self.assertEqual(sum(result["groups"].values()), 58)
        self.assertEqual(result["groups"]["16"], 17)
        for other in (
            {"paired": trace["paired"]},
            {"groups": []},
            {"output": ""},
            {"cache": ""},
            {"history": ""},
            {"first_ns": 10},
            {"widths": {}},
        ):
            with self.subTest(**other), self.assertRaises(ValueError):
                g.verify_row(row | other, key, gold, ref, None)

    def test_counterbalance(self):
        rows = [
            {v: {k: {"ms": n} for k in g.link.CASES} for v in g.VISITS}
            for n in (200, 50, 100, 100)
        ]
        mock = {"proof": {k: {"tokens": 50} for k in g.link.CASES}}
        report = g.summary(rows, mock)["aggregate"]["first"]["all"]
        self.assertEqual(
            (report["speedup"], report["pairs"], report["tokens"]), (2, [4, 1], 150)
        )
        self.assertEqual(g.ORDER, (None, "recent", "recent", None))


if __name__ == "__main__":
    unittest.main()
