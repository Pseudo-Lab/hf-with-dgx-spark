"""Offline checks for the public cold/replay comparison."""

import copy
import json
import unittest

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


if __name__ == "__main__":
    unittest.main()
