"""Offline checks for the BigCodeBench conversation builder."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import code4k as c


class TestCode4k(unittest.TestCase):
    def setUp(self):
        self.source = [
            {
                "task_id": str(i),
                "instruct_prompt": f"  q{i} ",
                "code_prompt": f"fn{i}: ",
                "canonical_solution": f"secret{i}  \n",
            }
            for i in range(9)
        ]
        self.served = []

    def render(self, messages, generate):
        if generate:
            self.served.append(messages)
        return list(range(10 * len(messages) + int(generate)))

    def test_consecutive_history(self):
        ids, meta = c.fit(self.source, 1, self.render, budget=70)
        self.assertEqual((meta["sized"], meta["next"], meta["history"]), (70, 90, 2))
        self.assertEqual(ids, list(range(61)))
        self.assertEqual(
            [[m["content"] for m in req] for req in self.served],
            [
                [
                    c.SYSTEM.format(lane=1),
                    "q5",
                    "```python\nfn5: secret5\n```",
                    "q6",
                    "```python\nfn6: secret6\n```",
                    "q7",
                ]
            ],
        )
        self.assertNotIn("secret7", str(self.served))

    def test_reject_bad_fit(self):
        for budget, lane in [(29, 0), (5000, 0), (70, -1), (70, 8), (70, True)]:
            with self.subTest(budget=budget, lane=lane), self.assertRaises(ValueError):
                c.fit(self.source, lane, self.render, budget)
        for fn in [lambda *_: [0] * 12, lambda m, g: [1] * (80 if g else len(m) * 10)]:
            with self.assertRaises(ValueError):
                c.fit(self.source, 0, fn, 70)
        self.assertFalse(self.served)

    def test_changed_receipt(self):
        data = c.ev.read(c.OUT / "inputs.json")
        c.validate(data)
        for key in ("task", "prefix", "input", "sized"):
            row = data["rows"][0]
            old = row[key]
            row[key] = data["rows"][1][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.validate(data)
            row[key] = old
        data["rows"].pop()
        with (
            patch.object(c, "STAMP", c.ev.fingerprint(data)),
            self.assertRaises(ValueError),
        ):
            c.validate(data)

    def test_changed_file(self):
        # No third-party package is needed to verify byte integrity.
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / c.PATH
            f.parent.mkdir()
            f.write_bytes(b"not parquet")
            with self.assertRaisesRegex(ValueError, "Wrong BigCodeBench"):
                c.tasks(Path(d))


if __name__ == "__main__":
    unittest.main()
