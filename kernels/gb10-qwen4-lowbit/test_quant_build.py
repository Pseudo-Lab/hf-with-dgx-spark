"""Negative controls for the cross-build evidence."""

import unittest
from copy import deepcopy

import quant_build_check as c


class Builds(unittest.TestCase):
    def test_ptx_only_local_prefix(self):
        entry = (
            b".visible .entry lane_pack(\n)\n{\n bra $L__BB19_6;\n$L__BB19_6:\n ret;\n}"
        )

        def read(t):
            return c.entry(t, "lane_pack")

        self.assertEqual(read(entry), read(entry.replace(b"BB19", b"BB21")))
        self.assertNotEqual(read(entry), read(entry.replace(b"_6", b"_9")))
        self.assertNotEqual(read(entry), read(entry.replace(b"ret", b"exit")))
        for bad in (
            entry + entry,
            entry.replace(b"ret", b"call"),
            entry.replace(b"BB19", b"BB18", 1),
        ):
            with self.assertRaises(ValueError):
                read(bad)

    def test_every_replay(self):
        rows = [c.read_data(c.ROOT, name.format(2)) for name in c.PATHS]
        self.assertEqual(c.teacher(*rows[3:])["teacher_logits"], 65639915520)
        invalid = deepcopy(rows[-1])
        invalid["records"][-1]["bf16"] = "0" * 64
        with self.assertRaises(ValueError):
            c.teacher(rows[3], rows[4], invalid)
        self.assertEqual(c.answers(rows, 2)["natural"], 38)
        rows[2]["passes"][1]["answers"] = "1" * 64
        with self.assertRaises(ValueError):
            c.answers(rows, 2)

    def test_encoded_and_packed_are_separate(self):
        row = c.read_data(c.ROOT, "lane-model/model3")
        original = c.materials(row, 3)
        row["matrices"][-1]["canonical"] = "a" * 64
        changed = c.materials(row, 3)
        self.assertNotEqual(original["canonical"], changed["canonical"])
        self.assertEqual(original["packed"], changed["packed"])
        row["matrices"][-1]["stores"]["packed3"]["bytes"] -= 1
        with self.assertRaises(ValueError):
            c.materials(row, 3)


if __name__ == "__main__":
    unittest.main()
