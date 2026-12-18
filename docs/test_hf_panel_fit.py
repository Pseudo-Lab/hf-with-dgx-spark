"""A partial comparison or fallback must not count as a verified panel."""

import unittest
from copy import deepcopy

from check_hf_panel_fit import spec
from test_hf_scan import eager, record


class Panel(unittest.TestCase):
    def test_cases(self):
        s = spec()
        self.assertEqual(len(s.stable(eager(s))), 127)
        rows = record(s)
        self.assertEqual(len(s.normalize(rows)), 127)
        i, first = next(
            (i, r) for i, r in enumerate(rows) if r["benchmark"] == "ExpertScale"
        )
        actual = [r["params"] for r in rows if r["benchmark"] == "ExpertScale"]
        self.assertEqual(len(actual), 8)
        self.assertEqual(
            {(x["operation"], x["bits"], x["cyclic"], x["panels"]) for x in actual},
            {
                (op, b, c, 8192)
                for op in ("rank", "fit")
                for b in (2, 3)
                for c in (True, False)
            },
        )
        for key, value in (
            ("verified", False),
            ("timing_mode", "eager"),
            ("benchmark_sha", "f" * 64),
            ("params", {**first["params"], "panels": 8191}),
            ("params", {**first["params"], "cyclic": int(first["params"]["cyclic"])}),
            ("ref_device_samples_ms", []),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(rows)
                bad[i][key] = value
                s.normalize(bad)
        for bad in (rows[:i] + rows[i + 1 :], rows + [first]):
            with self.assertRaises(ValueError):
                s.normalize(bad)


if __name__ == "__main__":
    unittest.main()
