"""Reject altered BF16 encodings, exception counts and fallback timings."""

import unittest
from copy import deepcopy

from check_hf_restore import CASES, expected, spec
from test_hf_scan import eager, record


class RestoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = spec()

    def test_preserves_other_workloads(self):
        s = self.suite
        self.assertEqual(len(s.normalize(record(s))), 36)
        self.assertEqual(len(s.stable(eager(s))), 36)
        self.assertEqual(len(s.params), 14)
        self.assertEqual(s.header()["input_and_output_bits"], s.params)

    def test_stream(self):
        counts = (61440, 65536, 125952, 0, 486400)
        for (rows, step), count in zip(CASES.values(), counts, strict=True):
            with self.subTest(rows=rows, step=step):
                fields = expected(rows, step)
                self.assertEqual(fields["exception_count"], count)
                self.assertEqual(fields["packed_bytes"], 6144 * rows + count * 4)
                self.assertEqual(fields["raw_bytes"], 8192 * rows)
        self.assertNotEqual(
            expected(512, -1)["bits_sha256"], expected(512, 32)["bits_sha256"]
        )

    def test_change(self):
        base = record(self.suite)
        for k, v in (
            ("bits_sha256", "1" * 64),
            ("width", 2048),
            ("rows", 30400),
            ("exception_stride", 0),
            ("exception_count", 65536),
            ("packed_bytes", 3145728),
            ("raw_bytes", 0),
        ):
            rows = deepcopy(base)
            row = next(t for t in rows if t["workload"] == "all_bits")
            row["params"][k] = v
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "workload"):
                self.suite.normalize(rows)

    def test_no_silent_eager(self):
        rows = record(self.suite)
        next(
            t
            for t in rows
            if t["workload"] == "exceptions" and t["benchmark"] == self.suite.focus
        )["timing_mode"] = "eager"
        with self.assertRaisesRegex(ValueError, "fallback"):
            self.suite.normalize(rows)


if __name__ == "__main__":
    unittest.main()
