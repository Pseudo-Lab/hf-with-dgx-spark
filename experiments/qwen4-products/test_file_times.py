"""Negative controls for the original GB10 filesystem comparison."""

import unittest
from unittest.mock import patch

import file_times as clock


class FileTimes(unittest.TestCase):
    def test_stat_precision(self):
        self.assertEqual(
            clock.timestamp("1970-01-01 00:01:05.987654321 +0000"), 65987654321
        )
        self.assertEqual(clock.timestamp("1970-01-01 00:00:00.000000001 +0000"), 1)
        for bad in (
            "-",
            "1970-01-01 00:00:00.3 +0000",
            "1970-01-01 00:00:00.000000000 +0900",
        ):
            with self.assertRaises(ValueError):
                clock.timestamp(bad)

    def test_release_does_not_read_checkout_timestamps(self):
        with patch.object(clock, "stamps", side_effect=AssertionError):
            records = clock.verify(clock.CAPTURE.read_bytes())
        self.assertEqual(len({r["attempt"] for r in records}), 71)
        self.assertEqual(sum(bool(r["outer_ns"]) for r in records), 18)
        for r in records:
            self.assertEqual(
                int(r["until_response_ns"]),
                int(r["response_write_ns"]) - int(r["directory_birth_ns"]),
            )

    def change(self, field, value, why):
        lines = clock.CAPTURE.read_bytes().splitlines(keepends=True)
        row = lines[2].rstrip(b"\n").split(b",")
        col = clock.COLUMNS.index(field)
        row[col] = value(row[col])
        lines[2] = b",".join(row) + b"\n"
        with self.assertRaisesRegex(ValueError, why):
            clock.verify(b"".join(lines))

    def test_no_rounded_or_relabelled_model(self):
        self.change(
            "model_ns", lambda b: str(int(b) // 10**9 * 10**9).encode(), "Inconsistent"
        )
        self.change("attempt", lambda v: v.replace(b"r2", b"r3"), "Inconsistent")
        self.change("response_sha256", lambda v: b"0" * len(v), "Inconsistent")

    def test_reversed_and_unsourced_time(self):
        self.change("response_birth_ns", lambda _: b"0", "file order")
        self.change(
            "response_write_ns", lambda v: str(int(v) + 1).encode(), "Inconsistent"
        )
        self.change(
            "assessment_write_ns", lambda v: str(int(v) + 1).encode(), "Unrecognized"
        )

    def test_missing_last_measurement(self):
        sample = clock.CAPTURE.read_bytes().splitlines(keepends=True)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            clock.verify(b"".join(sample[:-1]))


if __name__ == "__main__":
    unittest.main()
