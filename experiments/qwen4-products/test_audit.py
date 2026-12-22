"""Regression checks for the application evaluation. No GPU or browser required."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import audit
import tasks


class Checks(unittest.TestCase):
    def test_final_release_not_best_attempt(self):
        rows = [
            {"ns": 40, "tokens": 10, "test_ns": 3, "missed": []},
            {"ns": 50, "tokens": 20, "test_ns": 4, "missed": ["invalid", "choose"]},
            {
                "ns": 60,
                "tokens": 30,
                "test_ns": 5,
                "missed": ["invalid", "mobile", "hold"],
            },
        ]
        values = audit.breakdown(rows)
        self.assertEqual(values["ns"], 150)
        self.assertEqual(values["ns_with_tests"], 162)
        self.assertEqual(values["tokens"], 60)
        self.assertEqual(values["lost_on_change"], ["invalid"])
        self.assertEqual(values["fixed_on_repair"], ["choose"])
        self.assertEqual(values["lost_on_repair"], ["hold", "mobile"])

    def test_failures_cost_time_too(self):
        def sample(ok, n):
            return {
                "ns": int(1e9) * n,
                "test_ns": int(1e9),
                "passed": 17 if ok else 15,
                "accepted": ok,
                "core": 13 if ok else 12,
                "prompt": 11,
                "tokens": n * 100,
                "cache_values": 0,
                "eos": True,
                "strict": True,
            }

        cases = {c: [sample(True, 1), sample(c == "bench", 2)] for c in tasks.CASES}
        cases["trip"].append(sample(True, 4))
        cases["stock"].append(sample(False, 5))
        d = audit.totals(cases)
        self.assertEqual(
            (d["changed"], d["released"], d["attempts"], d["repairs"]), (1, 2, 8, 2)
        )
        self.assertEqual((d["browser_ns"], d["ns"]), (8_000_000_000, 18_000_000_000))
        self.assertEqual((d["tps"], d["released_hour_model"]), (100, 400))
        self.assertEqual(d["released_hour_with_tests"], round(7200 / 26, 3))
        self.assertIsNone(d["logits"])

    def test_bound_proofs(self):
        first = {
            "case": "bench",
            "turn": 1,
            "proof": {"output": "same", "logits": "gold", "cache": {"keys": 0}},
        }
        second = copy.deepcopy(first)
        audit.compare_reference([first], [second], scalar=True)
        for field in ("logits", "output", "cache"):
            with self.subTest(field=field):
                other = copy.deepcopy(second)
                other["proof"][field] = "changed"
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    audit.compare_reference([first], [other], scalar=True)
        with self.assertRaisesRegex(ValueError, "count"):
            audit.compare_reference([first], [], scalar=True)

    def test_do_not_credit_missing_files(self):
        incomplete = "<!doctype html><p>아직 쓰는 중"
        self.assertIsNone(tasks.extract(incomplete))
        case = "bench"
        one = {"chrome": "159.0", "document": None, "accepted": False}
        doc = tasks.digest(b"x")
        valid = {"chrome": "159.0", "document": doc, "accepted": True}
        res = {
            arm: {
                "cases": {c: [valid.copy(), valid.copy()] for c in tasks.CASES},
                "totals": {},
            }
            for arm in audit.ARMS
        }
        res["native"]["cases"][case][0] = one
        rows = [
            {
                "arm": arm,
                "case": c,
                "first": doc,
                "last": doc,
                "turn": 2,
                "day": {"stage": "complete", "failure": None},
                "upgrade": {"stage": "complete", "failure": None},
            }
            for arm in audit.ARMS
            for c in tasks.CASES
        ]
        first = rows[0]
        first["first"] = None
        with tempfile.TemporaryDirectory() as base:
            folder = Path(base)

            def recheck():
                (folder / "continuity.json").write_text(
                    json.dumps({"chrome": "159.0", "entries": rows})
                )
                audit.second_pass(folder, res)

            with self.assertRaisesRegex(ValueError, "Nonexistent"):
                recheck()
            first["upgrade"] = {"stage": "initial", "failure": "incomplete-document"}
            rows[1]["upgrade"] = {"stage": "upgrade", "failure": "row-list"}
            recheck()
            self.assertIsNone(res["native"]["extra"]["bench"]["upgrade"])
            self.assertIs(res["native"]["extra"]["trip"]["upgrade"], False)
            self.assertEqual(res["native"]["totals"]["upgrade_eligible"], 2)
            self.assertEqual(res["native"]["totals"]["upgraded"], 1)
            first["last"] = "edited"
            with self.assertRaisesRegex(ValueError, "different release"):
                recheck()
            rows.pop()
            with self.assertRaisesRegex(ValueError, "Dropped"):
                recheck()

    def test_sum_before_rounding(self):
        import decimal

        import request_times

        values = [3_001_200_812, 3_001_200_937, 140_000_000_001]
        decimals = [decimal.Decimal(request_times.nanos(v)) for v in values]
        self.assertEqual(int(sum(decimals) * 10**9), sum(values))
        self.assertNotEqual(decimals[0], decimals[1])
        for n in (0, True, -2, 1.2):
            with self.assertRaises(ValueError):
                request_times.nanos(n)

    def test_display_precision_and_independent_timeline(self):
        import request_times as rt

        # Both figures would display as 213 seconds in a whole-second UI.
        a, b = 213393170961, 213367098648
        self.assertEqual(round(a / 1e9), round(b / 1e9))
        self.assertNotEqual(rt.nanos(a), rt.nanos(b))
        self.assertEqual(a - b, 26072313)

        def row(i, ns):
            return (
                "native",
                "bench",
                i,
                674,
                2200,
                ns,
                10300000000,
                rt.nanos(ns),
                rt.nanos(10300000000),
                ns + 7000000,
                13,
                14,
                f"r{i}/tokens.json",
            )

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            rows = [row(1, a), row(2, b)]
            turns = []
            now = 0
            for record in rows:
                path = p / record[-1]
                path.parent.mkdir()
                path.write_text(json.dumps({"timing": {"first_ns": 123456789}}))
                end = now + record[9]
                turns.append(
                    {
                        "begin_ns": now,
                        "response_ns": end,
                        "assessment_ns": end + 10000000000,
                    }
                )
                now = end + 11000000000
            snapshot = rt.interval_series(p, "native", rows, {"turns": turns})
            self.assertEqual(snapshot["generation_and_tests_ns"], a + b + 20600000000)
            self.assertEqual(snapshot["file_interval_ns"], turns[-1]["assessment_ns"])
            self.assertEqual(snapshot["turns"][0]["first_token_ns"], 123456789)
            turns[1]["begin_ns"] = 0
            with self.assertRaisesRegex(ValueError, "independent"):
                rt.interval_series(p, "native", rows, {"turns": turns})

    def test_close_times_in_a_real_comparison(self):
        import measured

        inputs = [
            ["A", 2764, "213.393170961", True],
            ["B", 2781, "213.367098648", True],
            ["C", 2781, "23.356047124", True],
            ["D", 2926, "13.263130128", False],
        ]
        before = measured.expected(inputs, inputs[1])
        self.assertEqual(before["rows"][2][-2:], ["119.07", "9.14"])
        self.assertEqual(before["rows"][0][-2:], ["12.95", "0.99"])
        self.assertTrue(all(measured.compare(before, before).values()))
        for key, index in (("data", 1), ("ratios", 3)):
            after = copy.deepcopy(before)
            after["rows"][1][index] = after["rows"][0][index]
            self.assertFalse(measured.compare(after, before)[key])
        swapped = measured.expected(inputs, inputs[0])
        self.assertEqual(
            measured.compare(swapped, before),
            {"base": False, "ratios": False, "data": True},
        )

    def test_separate_headers_and_data(self):
        import columns

        table = {
            "labels": ["A", "B", "C"],
            "headers": [[10, 110], [110, 210], [210, 310]],
            "rows": [[[10, 110], [110, 210], [210, 310]]] * 6,
        }
        self.assertEqual(
            columns.compare(table), {"matching": 3, "count": 3, "separate": []}
        )
        table["rows"] = [[[10, 40], [40, 70], [70, 100]] for _ in range(6)]
        self.assertEqual(
            columns.compare(table), {"matching": 0, "count": 3, "separate": [2, 3]}
        )
        table["rows"][0][2] = [210, 310]
        self.assertEqual(
            columns.compare(table), {"matching": 0, "count": 3, "separate": [2]}
        )
        self.assertIsNone(columns.compare({"labels": [], "headers": [], "rows": []}))
        table["headers"][0] = [10, 9]
        with self.assertRaisesRegex(ValueError, "Invalid rectangle"):
            columns.compare(table)

    def test_gallery_escapes_active_content(self):
        import gallery

        template = (
            "<meta content=\"script-src 'sha256-replace'\">"
            + gallery.DATA
            + "</script><script>ok()</script>"
        )
        d = {"heading": "</script><b>&"}
        text = gallery.render(template, d)
        self.assertNotIn(d["heading"], text)
        self.assertEqual(
            json.loads(text.split(gallery.DATA)[1].split("</script>")[0]), d
        )
        self.assertNotIn("replace", text)
        self.assertEqual(text, gallery.render(text, d))
        with self.assertRaises(ValueError):
            gallery.render(text + "<script>bad()</script>", d)

    def test_request_windows(self):
        import request_times as t

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            root = folder / "bf16"
            first = root / "stock" / "r1"
            (first / "browser").mkdir(parents=True)
            payload = {
                "case": "stock",
                "turn": 1,
                "timing": {"total_ns": 3500000000},
                "input_ids": [0, 1],
                "output_ids": [2],
            }
            raw = json.dumps(payload).encode()
            (first / "tokens.json").write_bytes(raw)
            (first / "browser" / "assessment.json").write_text(
                json.dumps({"eval_ns": 199, "passed": {"add": True}})
            )
            trial = {
                "case": "stock",
                "turn": 1,
                "raw": tasks.digest(raw),
                "test_ns": 800,
            }
            (root / "run.json").write_text(json.dumps({"attempts": [trial]}))
            key = ("bf16", "stock", 1)
            data = t.rows(folder, "bf16", {key: 3600000000})
            self.assertEqual(data[0][3:5], [2, 1])
            self.assertEqual(data[0][7:9], ["3.500000000", "0.000000800"])
            with self.assertRaisesRegex(ValueError, "Short wall"):
                t.rows(folder, "bf16", {key: 1000000000})
            (first / "tokens.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "Changed token"):
                t.rows(folder, "bf16", {key: 3600000000})


if __name__ == "__main__":
    unittest.main()
