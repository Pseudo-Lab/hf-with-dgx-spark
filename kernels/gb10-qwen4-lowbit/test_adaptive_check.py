"""Reject inconsistent candidate sets and matrix provenance without a GPU."""

import copy
import hashlib
import unittest

import adaptive_check as check


def rows():
    return {
        key: [
            [1.0, 0.2, 1.0, n // check.BLOCKS[key] if key in check.BLOCKS else 0, 0, 0]
            for n in check.SIZES
        ]
        for key in check.TAGS
    }


class Adaptive(unittest.TestCase):
    def test_fit(self):
        data = {
            str(i): [[t, 1.0, 0.01, 2.0, 0.12 if i != 8 else 0.1] for t in check.STEPS]
            for i in range(9)
        }
        self.assertEqual(check.per_table(data)[8][-1], 0.05)
        for index, value in ((0, 33), (1, 2.0), (3, 1.0), (4, 0.2), (2, float("nan"))):
            bad = copy.deepcopy(data)
            bad["8"][-1][index] = value
            with self.assertRaises(ValueError):
                check.per_table(bad)

    def test_counts(self):
        self.assertEqual(check.totals(rows())["mid3x16"]["all"]["blocks"], 409_600)
        for tag, index, value in [
            ("fp3x8", 4, 1),
            ("if3x8", 5, 1),
            ("mid3x8", 3, 0),
            ("search4x16", 1, 0.3),
            ("search3x16", 1, float("inf")),
            ("ring", 0, 1.1),
            ("fit16", 2, -1),
            ("pair32", 4, True),
        ]:
            data = rows()
            data[tag][-1][index] = value
            with self.assertRaises(ValueError):
                check.totals(data)

    def test_streams(self):
        def stream(tag, i, n, w):
            k = f"{tag}-{i}.raw"
            return k, [check.stream_size(w, n), hashlib.sha256(k.encode()).hexdigest()]

        data = dict(
            stream(tag, i, n, w)
            for tag, w in check.BLOBS.items()
            for i, n in enumerate(check.SIZES)
        )
        self.assertEqual(check.validate_streams(data)["mid3x16"], 409_600 * 7 + 320)
        data["mid3x16-10.raw"][1] = data["mid3x16-11.raw"][1]
        with self.assertRaises(ValueError):
            check.validate_streams(data)
        del data["mid3x16-10.raw"]
        with self.assertRaises(ValueError):
            check.validate_streams(data)

    def test_overlap(self):
        self.assertEqual(len(check.INPUTS), 3)
        self.assertEqual(len(set(check.INPUTS)), 3)
        for i in range(40):
            for op in (0, 1):
                experts = [
                    {4 * s + (3 * i + op + t) % 4 for s in range(64)} for t in range(3)
                ]
                self.assertEqual(len(set.union(*experts)), 192)


if __name__ == "__main__":
    unittest.main()
