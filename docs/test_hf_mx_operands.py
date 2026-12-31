"""Check expert selection and tied labels without importing torch."""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_mx_operands as d


class Cases(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(d.select([256] * 256, 8192), (0, 256))
        self.assertEqual(d.select([0] * 248 + [8192] * 8, 8192), (248, 1024))
        for bad in (
            [256] * 255,
            [256] * 255 + [True],
            [256] * 254 + [513, -1],
            [256] * 255 + [255],
        ):
            with self.assertRaises(ValueError):
                d.select(bad, 8192)

    def test_committed(self):
        doc = json.loads((d.OUT / d.pf.filename(d.INDEX)).read_text())
        samples = doc["operands"]
        total = d.inspect(samples)
        self.assertTrue(12 * 256 <= total <= 12 * 1024)
        key = next(iter(samples))
        for field, value in (
            ("rows", 127),
            ("layer", True),
            ("expert", -1),
            ("counts", []),
            ("hashes", {}),
        ):
            test = copy.deepcopy(samples)
            test[key][0][field] = value
            with self.assertRaises(ValueError):
                d.inspect(test)
        for remove in (key, None):
            test = copy.deepcopy(samples)
            if remove:
                test.pop(remove)
            else:
                test[key].pop()
            with self.assertRaises(ValueError):
                d.inspect(test)


if __name__ == "__main__":
    unittest.main()
