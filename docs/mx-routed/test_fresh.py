"""Test proof, schedule and statistical checks with fabricated, deterministic inputs."""

import copy
import unittest
from unittest.mock import patch

import fresh_check as f
from fresh_check import ev

D = "e" * 64
ITEM = ["Test", 3, 100, D]


def fixture():
    n = 101
    state = {}
    for name, count, size in (
        ("conv", 32, 1056770),
        ("recurrent", 30, 15728640),
        ("length", 30, 30),
        ("keys", 10, 5120 * n),
        ("values", 10, 5120 * n),
        ("tail", 10, 10240),
        ("groups", 10, 1280 * ((n + 3) // 4)),
    ):
        state[name] = {"tensors": count, "elements": size, "sha256": D}
    answer = {
        "input": D,
        "output": ev.fingerprint([32, ev.EOS[0]]),
        "logits": D,
        "tokens": 2,
        "eos": True,
        "first": "A",
        "letter": "A",
        "choice": "A",
        "correct": True,
        "first_correct": True,
        "choice_correct": True,
        "letters": [2.0, 1.0, 0.0, -1.0],
        "cache": state,
    }
    base = {"proof": ev.fingerprint(answer), "first": 32}
    controls = {
        "usual": base
        | {
            "deferred": False,
            "primed": True,
            "drafted": [2],
            "checked": [2],
            "accepted": [0],
        },
        "later": base
        | {
            "deferred": True,
            "primed": False,
            "drafted": [],
            "checked": [],
            "accepted": [],
        },
    }
    timed = []
    for mode, total in zip(
        ("usual", "later", "later", "usual"), (100, 90, 72, 80), strict=True
    ):
        t = {k: answer[k] for k in ("tokens", "input", "output", "eos")}
        t.update(first=25, last=total - 1, total=total)
        timed.append(
            {"policy": mode, "control": ev.fingerprint(controls[mode]), "result": t}
        )
    return {"index": 0, "answer": answer, "controls": controls, "timed": timed}


class Test(unittest.TestCase):
    def test_exploratory(self):
        x = fixture()
        y = copy.deepcopy(x["answer"])
        out = f.explorations([x], [y])
        self.assertEqual(out["cross"]["same_ids"], 1)
        self.assertEqual(out["proposals"]["later"]["drafted"], 0)
        self.assertEqual(out["proposals"]["usual"]["drafted"], 2)
        y.update(correct=False, output="a" * 64, logits="b" * 64, letter="C")
        out = f.explorations([x], [y])
        self.assertEqual(out["cross"]["gains"], 1)
        self.assertEqual(out["cross"]["same_ids"], 0)
        y.update(input="b" * 64)
        with self.assertRaises(ValueError):
            f.explorations([x], [y])

    def test_order(self):
        t = fixture()
        row = f.group_row(t, 0, ITEM, "A")
        self.assertEqual(row["group"], "two")
        self.assertEqual(row["legs"]["usual"]["usual"]["total"], 100)
        self.assertEqual(row["legs"]["later"]["usual"]["total"], 80)
        stats = f.stats([row])
        self.assertEqual(stats["first_correct"], 1)
        self.assertEqual(stats["choice_correct"], 1)
        self.assertEqual(stats["first"]["reduction_pct"], 0)
        self.assertEqual(stats["total"]["runs_per_policy"], 2)
        self.assertEqual(stats["total"]["usual_sum_ns"], 180)
        self.assertEqual(stats["total"]["later_sum_ns"], 162)
        self.assertAlmostEqual(stats["total"]["reduction_pct"], 10)
        self.assertAlmostEqual(stats["total"]["median_saved_ms"], 9 / 1e6)
        self.assertEqual(stats["total"]["faster"], 1)
        self.assertEqual(stats["total"]["usual_s"], 90e-9)
        self.assertEqual(f.stats([]), {"n": 0})
        with self.assertRaises(ValueError):
            f.group_row(t, 0, ITEM, "B")
        t["index"] = 1
        with self.assertRaises(ValueError):
            f.group_row(t, 1, ITEM)
        t["timed"] = t["timed"][2:] + t["timed"][:2]
        f.group_row(t, 1, ITEM)

    def test_broken_controls(self):
        t = fixture()
        for key, value in (
            ("first", 34),
            ("proof", "f" * 64),
            ("primed", True),
            ("checked", [1]),
            ("deferred", False),
        ):
            b = copy.deepcopy(t)
            b["controls"]["later"][key] = value
            for clock in b["timed"]:
                clock["control"] = ev.fingerprint(b["controls"][clock["policy"]])
            with self.subTest(field=key), self.assertRaises(ValueError):
                f.group_row(b, 0, ITEM)
        for key, value in (
            ("input", "a" * 64),
            ("tokens", 1),
            ("output", D),
            ("last", 101),
            ("total", False),
        ):
            b = copy.deepcopy(t)
            b["timed"][0]["result"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                f.group_row(b, 0, ITEM)
        with self.assertRaises(ValueError):
            f.group_row(t | {"timed": t["timed"][:-1]}, 0, ITEM)
        t["answer"]["cache"]["keys"]["elements"] += 1
        with self.assertRaises(ValueError):
            f.group_row(t, 0, ITEM)

    def test_longer_answer(self):
        t = fixture()
        a = t["answer"] | {"tokens": 3, "output": ev.fingerprint([32, 12, ev.EOS[0]])}
        controls = t["controls"]
        for row in controls.values():
            row.update(
                primed=True,
                drafted=[1],
                checked=[1],
                accepted=[0],
                proof=ev.fingerprint(a),
            )
        controls["usual"]["accepted"] = [1]
        self.assertEqual(f.record(a, controls), "continued")
        a.update(first="other", output=ev.fingerprint([99, 12, ev.EOS[0]]))
        both = controls["usual"] | {"first": 99, "proof": ev.fingerprint(a)}
        self.assertEqual(f.record(a, dict.fromkeys(f.ORDER, both)), "other")
        with self.assertRaises(ValueError):
            f.record(a, {"usual": both, "later": both | {"drafted": [2]}})

    def test_resampling_keeps_strata_and_pairs(self):
        rows = [
            {"subject": s, "clocks": [i + 1, (i + 1) * (1 + j)]}
            for j, s in enumerate(("a", "b"))
            for i in range(5)
        ]
        with (
            patch.object(f.draw, "SUBJECTS", ("a", "b")),
            patch.object(f.draw, "ROWS", 5),
            patch.object(f, "REPEATS", 400),
        ):
            x = f.interval(rows)
            self.assertEqual(x, f.interval(rows))
            self.assertLess(x[0], -50)
            self.assertGreater(x[1], -50)
            for row in rows:
                row["clocks"][1] = row["clocks"][0] * 2
            self.assertEqual(f.interval(rows), [-100, -100])
            for row in rows:
                row["clocks"] = [100, 80] if row["subject"] == "a" else [100, 120]
            self.assertEqual(f.interval(rows), [0, 0])
            with self.assertRaises(ValueError):
                f.interval(rows[:-1])


if __name__ == "__main__":
    unittest.main()
