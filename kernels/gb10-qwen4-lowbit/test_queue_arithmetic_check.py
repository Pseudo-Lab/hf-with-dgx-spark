"""Negative controls for the arithmetic diagnosis, independent of the model."""

import unittest

import queue_arithmetic_check as c
from test_queue32_example import mock_run


class Tests(unittest.TestCase):
    def test_reuse(self):
        rows = [{"tokens": 3, "output": j} for j in range(36)]
        values = {
            "results": rows,
            "schedule": c.schedule(rows),
            "variant": ["both", "p8w16", True],
        }
        c.queue("wide", values, rows)
        self.assertEqual(values["schedule"][33], [1, 2, 4])
        with self.assertRaises(ValueError):
            c.queue("wide-reverse", values, rows)
        with self.assertRaises(ValueError):
            c.queue("combined", values, rows)
        values["schedule"][33][1] = 1
        with self.assertRaises(ValueError):
            c.queue("wide", values, rows)

    def test_answer(self):
        ids = c.digits("62") + [248046]
        self.assertEqual(ids, [21, 17, 248046])
        row = {
            "first": 5.0,
            "digits": [0.0] * 10,
            "ids": ids,
            "proof": {
                "tokens": 3,
                "output": c.digest(ids),
                "logits": "3" * 64,
                "eos": True,
                "cache": {},
            },
        }
        row["digits"][6] = 5.0
        from unittest.mock import patch

        with patch.object(c.ev, "cache_size", return_value=1) as verify:
            self.assertTrue(c.answer(33, row))
            verify.assert_called_once_with({}, 44)
            self.assertFalse(c.answer(34, row))
            row["digits"][1] = 5.0
            with self.assertRaises(ValueError):
                c.answer(33, row)
            row["digits"][1] = float("nan")
            with self.assertRaises(ValueError):
                c.answer(33, row)
            row["digits"][1] = 4.0
            row["proof"]["output"] = "4" * 64
            with self.assertRaises(ValueError):
                c.answer(33, row)

    def test_cli(self):
        plain = mock_run(False)
        preset = mock_run(True)
        reverse = mock_run(True)
        serial = []
        traces = []
        for i in range(c.N):
            for row in (plain[i], preset[i], reverse[c.N - i - 1]):
                row["prompt_tokens"] = c.LENGTH
                row["text"] = str(i)
            serial.append(
                {
                    k: plain[i][k]
                    for k in (
                        "prompt_tokens",
                        "text",
                        "generated_ids",
                        "profile",
                        "engine",
                        "thinking",
                        "draft",
                        "screen_head",
                        "rust_gate_kv",
                        "rust_w3",
                        "rust_delta",
                    )
                }
            )
            traces.append({"ids": serial[-1]["generated_ids"], "text": str(i)})
        table = {
            "commit": c.CLI_COMMIT,
            "explicit": plain,
            "preset": preset,
            "serial": serial,
            "reverse": reverse,
        }
        c.ev.sha(c.check_cli(table, traces))
        for key in ("serial", "explicit", "preset", "reverse"):
            altered = [*table[key]]
            altered[0] = dict(altered[0], text="x")
            with self.assertRaises(ValueError):
                c.check_cli({**table, key: altered}, traces)
        serial[1]["slot"] = 0
        with self.assertRaises(ValueError):
            c.check_cli(table, traces)


if __name__ == "__main__":
    unittest.main()
