"""Checks use synthetic directory data and locally recorded counts only."""

import struct
import unittest
from unittest.mock import patch

import young_storage as ys


class TestAccounting(unittest.TestCase):
    def test_directory(self):
        def s(text):
            return struct.pack("<Q", len(text)) + text

        raw = (
            struct.pack("<4sIQQ", b"GGUF", 3, 2, 1)
            + s(b"general.alignment")
            + struct.pack("<II", 4, 32)
            + s(b"a")
            + struct.pack("<IQIQ", 1, 100, 42, 0)
            + s(b"b")
            + struct.pack("<IQIQ", 1, 32, 42, 128)
        )
        aligned = raw + b"\0" * (-len(raw) % 32)
        d = ys.directory(aligned, len(aligned) + 160)
        self.assertEqual([r["size"] for r in d["rows"]], [128, 32])
        with self.assertRaises(ValueError):
            ys.directory(raw[:-3], 1000)
        with self.assertRaises(ValueError):
            ys.directory(raw[:-8] + bytes(8) + bytes(32), 1000)
        with self.assertRaises(ValueError):
            ys.directory(aligned, len(aligned) + 127)

    def test_offsets(self):
        for nc in (512, 1024):
            tab, length = ys.layout(nc)
            hdr = struct.pack("<4sIII768Q", b"DQVL", 4, 7, 256, *tab)
            first = struct.pack(
                "<4sHHIIIIQ", b"DQV4", 4, nc, 512, 2048, 0, nc.bit_length() - 1, 6160
            )
            self.assertEqual(ys.layer(7, hdr, first, [length], length + 16), nc)
            for args in (
                (6, hdr, first, [length], length + 16),
                (7, hdr[:-8] + bytes(8), first, [length], length + 16),
                (7, hdr, first[:-8] + bytes(8), [length], length + 16),
                (7, hdr, first, [length], length),
                (7, hdr, first, [length - 1], length + 16),
            ):
                with self.assertRaises(ValueError):
                    ys.layer(*args)

    def test_wrong_range(self):
        for status, cr, data in (
            (200, None, b"wrong"),
            (206, "bytes 0-2/5", b"abc"),
            (206, "bytes 1-3/5", b"ab"),
            (206, "bytes 1-3/5", b"abcd"),
        ):
            with patch.object(ys.request, "urlopen") as read:
                response = read.return_value.__enter__.return_value
                response.status = status
                response.headers = {"Content-Range": cr}
                response.read.return_value = data
                with self.assertRaises(ValueError):
                    ys.partial(1, 3, 5)
                if status == 200:
                    response.read.assert_not_called()

    def test_counts(self):
        rep = ys.saved()
        ys.validate(rep)
        self.assertEqual(rep["expert_bytes"], 9690563200)
        self.assertEqual(rep["deployment_bytes"], 23700599980)
        rep["layers"][1]["centroids"] = 512
        with self.assertRaises(ValueError):
            ys.validate(rep)
        wrong = ys.saved()
        wrong["inventory"]["restore"]["files"] -= 1
        with self.assertRaises(ValueError):
            ys.validate(wrong)


if __name__ == "__main__":
    unittest.main()
