"""Adversarial grid-order, embedding, storage and source checks."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import matrix_model_check as check


def sample():
    def row(j):
        return {
            "layer": j // 2,
            "side": check.packet.mix.fit.GEOMETRY[j % 2][0],
            "input": str(j),
            "canonical": str(2 * j),
            "stores": {name: {"bytes": 42, "sha256": str(j)} for name in check.TAGS},
        }

    def book(j):
        p = [0xBE80 + j, 0xBE00, 0x3E00, 0x3E80]
        return [p, [x ^ 32768 for x in p]] * 42

    return {
        "arm": "packet2",
        "model": "q",
        "controls": {},
        "anchors": {},
        "assignment": ["84"] * 40,
        "bits": 2,
        "capacity": 2048,
        "fit": "old",
        "inputs": "test",
        "panel": "panel",
        "ple_fit": "ple",
        "revision": "q4",
        "source": "base",
        "build": {check.ev.HERE.name: {"kernel": {"commit": "a" * 40}}},
        "sources": {"src/sign_words.rs": "old", "mix23_model_run.py": "first"},
        "shards": [{"source": i, "packed": i + 1} for i in range(128)],
        "matrices": [row(j) for j in range(80)],
        "levels": [book(j) for j in range(80)],
    }


class Grid(unittest.TestCase):
    def test_order(self):
        s = sample()
        tables = check.matrix_tables(s)
        self.assertEqual(len(tables), 80)
        for i, v in enumerate(tables.values()):
            self.assertEqual(v[:84], s["levels"][i])
            self.assertEqual(len(v), 128)
        s["matrices"][3], s["matrices"][4] = s["matrices"][4], s["matrices"][3]
        with self.assertRaisesRegex(ValueError, "order"):
            check.matrix_tables(s)

    def test_cancel_mirror(self):
        s = sample()
        s["levels"][76][5][1] ^= 1
        with self.assertRaisesRegex(ValueError, "mirror"):
            check.matrix_tables(s)
        with self.assertRaisesRegex(ValueError, "80"):
            check.matrix_tables(sample() | {"levels": []})

    def test_stores(self):
        s = sample()
        t = deepcopy(s)
        t["sources"]["mix23_model_run.py"] = "second"
        self.assertEqual(check.match(s, t), 0)
        item = t["matrices"][53]
        item["canonical"] = "changed"
        for name in ("packet2", "wide2"):
            item["stores"][name]["sha256"] = "new"
            with self.assertRaisesRegex(ValueError, "payload"):
                check.match(s, t)
        item["stores"]["packed2"]["sha256"] = "new"
        self.assertEqual(check.match(s, t), 1)
        item["stores"]["wide2"]["bytes"] += 1
        with self.assertRaisesRegex(ValueError, "payload"):
            check.match(s, t)

    def test_anchors(self):
        s = sample()
        for key in (
            "revision",
            "assignment",
            "arm",
            "source",
            "capacity",
            "fit",
            "ple_fit",
            "inputs",
            "bits",
            "model",
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "control"):
                check.match(s, s | {key: "bad"})
        t = deepcopy(s)
        t["shards"][-1]["packed"] = 0
        with self.assertRaisesRegex(ValueError, "n-gram"):
            check.match(s, t)
        t = deepcopy(s)
        t["sources"]["src/sign_words.rs"] = "new"
        with self.assertRaisesRegex(ValueError, "implementation"):
            check.match(s, t)
        t = deepcopy(s)
        t["build"]["extra"] = {"kernel": {"commit": "b" * 40}}
        with self.assertRaisesRegex(ValueError, "Mixed kernel"):
            check.match(s, t)

    def test_all_sources(self):
        s = sample()
        with patch.object(check.subprocess, "check_output") as diff:
            diff.return_value = check.ev.HERE.name + "/matrix_grid.rs\n"
            check.implementations(s, s)
            for line in (
                "gb10-qwen4-attention/src/lib.rs",
                "gb10-qwen4-lowbit/src/sign_words.rs",
                "x/device.ptx",
            ):
                diff.return_value = line + "\n"
                with self.assertRaisesRegex(ValueError, "packages"):
                    check.implementations(s, s)


if __name__ == "__main__":
    unittest.main()
