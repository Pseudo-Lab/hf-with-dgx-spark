"""Offline checks for the public cold/replay comparison."""

import copy
import json
import unittest

import spark_followup as f
import spark_update as u


class Update(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = u.s.frozen()
        raw = (u.DEST / "increment.json").read_bytes()
        cls.d = json.loads(raw)
        cls.current = u.rebuild(cls.d, cls.old)
        cls.main = u.spark_panel.main_rows(cls.current)

    def test_sizes(self):
        self.assertEqual(len(self.main), 17)
        self.assertEqual(len(u.spark_panel.main_rows(self.old)), 16)
        for n in u.LENGTHS:
            verified = [r for r in self.main if r["cold"].get(n, {}).get("verified")]
            self.assertEqual(len(verified), 14)
        self.assertEqual(self.main[0]["concurrency"]["8"]["rate"], 472.372)

    def test_reuse(self):
        for lane, field, value in (
            ("cold", "cached_tokens", [0, 0, 1]),
            ("cold", "cached_tokens", [False, 0, 0]),
            ("cold", "cached_tokens", [None, 0, 0]),
            ("warm_replay", "tokens_s", float("nan")),
            ("warm_replay", "cached_tokens", [32768, 0, 32769]),
            ("warm_replay", "ttft_s", 0.001),
            ("cold", "tokens_s", 1),
        ):
            with self.subTest(lane=lane, field=field), self.assertRaises(ValueError):
                x = copy.deepcopy(self.d)
                m = self.main[0]
                x["reads"][m["id"]]["32768"][lane][field] = value
                u.rebuild(x, self.old)

    def test_retirement(self):
        bad = copy.deepcopy(self.d)
        bad["retired"][0] = self.main[0]["id"]
        with self.assertRaises(ValueError):
            u.rebuild(bad, self.old)

    def test_escape(self):
        bad = copy.deepcopy(self.current)
        bad["runs"][0]["vendor"] = "</script><script>unsafe"
        self.assertNotIn(b"<script>unsafe", u.html(bad, self.d))


class Followup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = u.s.frozen()
        cls.prior = f.earlier()
        cls.delta = json.loads((f.DEST / "sparkles.json").read_bytes())
        cls.panel, cls.data = f.rebuild(cls.delta, cls.prior, cls.base)

    def test_previous_unchanged(self):
        self.assertEqual(self.prior, f.earlier())
        current = {r["id"]: r for r in self.panel["runs"]}
        previous = u.rebuild(self.prior, self.base)
        self.assertEqual(len(current), 81)
        self.assertEqual({f.NEW}, set(current) - {r["id"] for r in previous["runs"]})
        for r in previous["runs"]:
            expected = r | {"selected": False} if r["id"] == f.PREV else r
            self.assertEqual(expected, current[r["id"]])
        for k, r in self.prior["reads"].items():
            self.assertEqual(r, self.data["reads"][k])
        self.assertEqual(current[f.NEW]["passed"], current[f.PREV]["passed"])
        self.assertEqual(current[f.NEW]["nll"], current[f.PREV]["nll"])
        self.assertEqual(self.delta, f.reduce_delta(self.data))

    def test_archive(self):
        view = u.html(self.panel, self.data).decode()
        self.assertIn(f.SHA, view)
        self.assertIn("공개 기록 81건", view)
        self.assertIn("새 기록 6건", view)
        self.assertNotIn(u.SHA, view)
        self.assertEqual(
            self.delta["reads"]["32768"]["warm_replay"]["cached_tokens"], [32767] * 3
        )

    def test_mutations(self):
        for mutate in (
            lambda d: d["run"].update(id=f.PREV),
            lambda d: d["run"].update(selected=1),
            lambda d: d["run"]["concurrency"]["8"].update(rate=395.655),
            lambda d: d["reads"]["8192"]["cold"].update(cached_tokens=[False] * 3),
            lambda d: d["reads"]["32768"]["warm_replay"].update(
                cached_tokens=[32768] * 3
            ),
            lambda d: d["reads"]["32768"]["cold"].update(tokens_s=8812.9),
        ):
            with self.assertRaises(ValueError):
                d = copy.deepcopy(self.delta)
                mutate(d)
                f.rebuild(d, self.prior, self.base)


if __name__ == "__main__":
    unittest.main()
