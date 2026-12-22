"""Checks independent of the Rust compiler and the full GPU decoder."""

import copy
import tempfile
import unittest
from pathlib import Path

import lane_ties as ties

ev = ties.ev


class EncoderAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj = ev.read(ties.OUT)
        cls.refs = ties.refs(False, ev.OUT.parent)

    def test_full(self):
        rows = self.obj["matrices"]
        tally = ties.audit(self.obj, self.refs)
        size = sum(256 * m * k for _, m, k in ties.GEOMETRY) * 40
        self.assertEqual(size, 32_212_254_720)
        for bits, counts in tally.items():
            self.assertGreater(counts["last_values"], counts["table_values"])
            self.assertGreater(counts["table_values"], 0)
            self.assertGreater(counts["level_values"], 0)
            self.assertEqual(counts["reduction"], {"2": 3, "3": 1}[bits])
            self.assertEqual(
                counts["reduction"],
                sum(len(row["bits"][bits]["locations"]) for row in rows),
            )
            self.assertTrue(all(row["bits"][bits]["counts"]["words"] for row in rows))

    def test_invalid_counts(self):
        for k, bad in (
            ("digits", False),
            ("words", 0),
            ("tag", -1),
            ("tree_groups", 1),
            ("level_values", 1 << 32),
        ):
            record = copy.deepcopy(self.obj["matrices"][0])
            record["bits"]["2"]["counts"][k] = bad
            with self.assertRaises(ValueError):
                ties.check_item(record, 1 << 26)
        record = copy.deepcopy(self.obj["matrices"][0])
        record["bits"]["3"]["last"] = record["bits"]["3"]["first"]
        with self.assertRaisesRegex(ValueError, "Code counts"):
            ties.check_item(record, 1 << 26)

    def test_location_bounds(self):
        record = copy.deepcopy(self.obj["matrices"][56])
        raw = record["bits"]["2"]
        self.assertIn(30_897_374, raw["locations"])
        for idx in (-1, 1 << 26, True):
            raw["locations"][0] = idx
            with self.assertRaisesRegex(ValueError, "reduction"):
                ties.check_item(record, 1 << 26)
        raw["locations"][0] = 30_897_374
        raw["tree"] = raw["first"]
        with self.assertRaisesRegex(ValueError, "reduction"):
            ties.check_item(record, 1 << 26)

    def test_independent(self):
        record = copy.deepcopy(self.obj["matrices"][5])
        record["bits"]["2"]["first"] = "a" * 64
        record["bits"]["2"]["tree"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "CPU and GPU"):
            ties.validate_matrix(record, 5, self.refs[-1])
        with self.assertRaisesRegex(ValueError, "Unexpected matrix"):
            ties.validate_matrix(record, 7, self.refs[-1])
        a = copy.deepcopy(self.obj["sample"])
        a["bits"]["3"]["last"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "sample mismatch"):
            ties.validate_sample(a, self.refs[1])

    def test_pieces(self):
        m, rows = ties.split_record(self.obj)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def piece(i, j, **kw):
                d = m | kw | {"matrices": rows[i:j]}
                path = root / f"part-{i:02d}-{j:02d}.json"
                ties.write(path, d | {"verified": ev.fingerprint(d)})
                return path

            piece(0, 17)
            with self.assertRaisesRegex(ValueError, "80"):
                ties.assemble(root)
            bad = piece(17, 80, driver="a" * 64)
            with self.assertRaisesRegex(ValueError, "Mixed runs"):
                ties.assemble(root)
            bad.unlink()
            piece(17, 80)
            self.assertEqual(ties.assemble(root), self.obj)
            duplicate = piece(0, 1)
            with self.assertRaisesRegex(ValueError, "80"):
                ties.assemble(root)
            duplicate.unlink()
            changed = copy.deepcopy(self.obj)
            changed["matrices"][1]["layer"] = 97
            with self.assertRaisesRegex(ValueError, "Changed"):
                ties.split_record(changed)
            changed.pop("verified")
            with self.assertRaisesRegex(ValueError, "matrix"):
                ties.audit(changed | {"verified": ev.fingerprint(changed)}, self.refs)


if __name__ == "__main__":
    unittest.main()
