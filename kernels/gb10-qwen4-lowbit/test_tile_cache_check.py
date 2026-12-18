"""Detect a stale W3 pair or reordered projection measurements on CPU."""

import unittest

import tile_cache_check as c


class TestCache(unittest.TestCase):
    def test_handle_schedule(self):
        tag = c.ORDER[0]
        valid = [[tag, k, 16 * (i + 1), 256, 128, 8] for i, k in enumerate(c.KEYS)] * 40
        row = {"weights": valid}
        c.launches(row, tag)
        for invalid in (valid[2:], valid[::-1], valid[:1] + valid[2:]):
            with self.assertRaisesRegex(ValueError, "Wrong W3"):
                c.launches({"weights": invalid}, tag)
        with self.assertRaisesRegex(ValueError, "Wrong W3"):
            c.launches(row, c.ORDER[1])
        valid[1][2] = 16
        with self.assertRaisesRegex(ValueError, "Wrong W3"):
            c.launches(row, tag)

    def test_duplicate_or_reordered(self):
        ref = "a" * 64
        old, new = c.ORDER
        cases = {
            "expected": ref,
            "outputs": dict.fromkeys(c.ORDER, ref),
            "trials": [[[old, 14], [new, 10]], [[new, 10], [old, 12]]] * 8,
        }
        d = dict.fromkeys(c.column.SIDES, cases)
        self.assertEqual(c.column.projection(d, order=c.ORDER)["up"]["wins"], 8)
        cases["trials"][0][0][0] = new
        with self.assertRaisesRegex(ValueError, "Wrong measurement"):
            c.column.projection(d, order=c.ORDER)
        cases["trials"][0][0][0] = old
        cases["outputs"][old] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Projection changed"):
            c.column.projection(d, order=c.ORDER)

    def test_mismatched_module(self):
        old, new = c.ORDER
        d = {
            "predecessor": c.PREVIOUS,
            "ptx": {old: c.BEFORE, new: c.AFTER},
            "arms": {old: {"ptx": c.BEFORE}, new: {"ptx": c.AFTER}},
        }

        def run():
            c.base.identities(
                d,
                False,
                revision=c.PREVIOUS,
                before=c.BEFORE,
                after=c.AFTER,
                order=c.ORDER,
            )

        run()
        d["arms"][old]["ptx"] = c.AFTER
        with self.assertRaisesRegex(ValueError, "Wrong kernel"):
            run()


if __name__ == "__main__":
    unittest.main()
