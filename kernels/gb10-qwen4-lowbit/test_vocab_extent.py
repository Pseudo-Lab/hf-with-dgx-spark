"""Adversarial replay of the vocabulary extent diagnostic without a GPU."""

import base64
import hashlib
import unittest

import vocab_extent as target


def fixture():
    a = bytes(2 * target.N)
    b = a[:-1] + b"\x80"
    large = hashlib.sha256(a).hexdigest()
    small = hashlib.sha256(b).hexdigest()
    return {
        "seed": 741,
        "x": large,
        "weights": small,
        "d16": base64.b64encode(a),
        "serial96": base64.b64encode(b),
        "d32": large,
        "triton": large,
        "trees": [
            {"width": w, "digest": large if w == 16 else small} for w in target.WIDTHS
        ],
        "results": [
            {"rows": n, "offset": o, "digest": small if n <= 512 else large}
            for n, o in target.GEOMETRY
        ],
    }


class TestExtent(unittest.TestCase):
    def test_signed_zero(self):
        self.assertEqual(target.compare(fixture())["diff"], [[31, 95, 0, 32768]])

    def test_wrong_size(self):
        row = fixture()
        row["d16"] = row["d16"][:-4]
        with self.assertRaises(ValueError):
            target.compare(row)

    def test_changed_full_tail(self):
        row = fixture()
        row["results"][-1]["digest"] = row["results"][0]["digest"]
        with self.assertRaises(ValueError):
            target.compare(row)

    def test_wrong_offset(self):
        row = fixture()
        row["results"][-2]["offset"] += 1
        with self.assertRaises(ValueError):
            target.compare(row)

    def test_wrong_order(self):
        row = fixture()
        row["trees"][4]["digest"] = row["trees"][3]["digest"]
        with self.assertRaises(ValueError):
            target.compare(row)

    def test_wrong_backend(self):
        for field in ("triton", "d32"):
            row = fixture()
            row[field] = row["weights"]
            with self.assertRaises(ValueError):
                target.compare(row)

    def test_missing_size(self):
        row = fixture()
        del row["results"][-1]
        with self.assertRaises(ValueError):
            target.compare(row)


if __name__ == "__main__":
    unittest.main()
