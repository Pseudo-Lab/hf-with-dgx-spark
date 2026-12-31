"""Validate fixed storage, sign symmetry, scalar choices and independent selection."""

import copy
import unittest

import dual_grid as runner
import dual_grid_check as app


class BankTests(unittest.TestCase):
    def test_masks(self):
        for name in app.MODES:
            sign, bank = app.banks(name, [2] * 42)
            self.assertEqual(sign, app.WALSH if name.startswith("walsh") else [2] * 42)
            self.assertTrue(all(v % 2 == 0 for v in sign + bank))
            self.assertEqual(
                sum(v.bit_count() for v in bank), 0 if name.endswith("control") else 168
            )
        self.assertEqual(app.WALSH[:8], [0, 170, 204, 102, 240, 90, 60, 150])
        self.assertEqual(app.banks("search-pair", [0] * 42)[1], [0xAA] * 42)
        self.assertEqual(app.banks("walsh-half", [])[1], [0xF0] * 42)

    def test_scalar(self):
        # All tag pairs have the same values but tag zero wins exact ties.
        # Bank one has magnitudes 5 to 8. Only the odd tag can fit a negative.
        levels = [[0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100]] * 42
        xs = [1, 2, 3, 4, 5, 6, 7, 8]
        sign, bank = app.banks("walsh-half", [])
        self.assertEqual(runner.scalar(xs, levels, sign, bank), 0x32103210)
        self.assertEqual(
            runner.scalar([-v for v in xs], levels, sign, bank), 0x32103218
        )
        self.assertEqual(len(app.levels(levels)), 42 * 16)
        with self.assertRaises(ValueError):
            app.levels([levels[0][::-1]] + levels[1:])

    def test_search(self):
        old = {
            "winner": "base",
            "sets": {"base": {"step": 0, "trace": [[0, 0.5, 0.51, 0.4, 0.41]]}},
        }
        start = {
            "round": 0,
            "masks": app.WALSH,
            "fit": 0.51,
            "screen": 0.41,
            "updates": [],
        }
        next_masks = [2] + app.WALSH[1:]
        step = {
            "round": 1,
            "masks": next_masks,
            "fit": 0.49,
            "screen": 0.42,
            "updates": [[0, 0, 2, 0.1, 0.2]],
        }
        last = step | {"round": 2, "updates": []}
        d = {"trace": [start, step, last], "selected": 0}
        self.assertEqual(app.moves(d, old), app.WALSH)
        for patch in (
            {"fit": 0.6},
            {"masks": app.WALSH},
            {"updates": [[0, 0, 2, 0.1, 0.09]]},
        ):
            invalid = copy.deepcopy(d)
            invalid["trace"][1].update(patch)
            with self.assertRaises(ValueError):
                app.moves(invalid, old)

    def test_stopping_point(self):
        records = {
            n: {
                "trace": [[i, 0.2, 0.3, 0.4, 0.5] for i in app.STEPS],
                "step": 0,
                "digest": "a" * 64,
            }
            for n in app.MODES
        }
        key = "search-half"
        records[key]["trace"][2][3] = 0.31
        with self.assertRaises(ValueError):
            app.select(records)
        records[key]["step"] = 2
        self.assertEqual(app.select(records), key)
        records[key]["trace"][0][2] = 0.33
        with self.assertRaises(ValueError):
            app.select(records)

    def test_record(self):
        data = app.ev.read(app.OUT / "fit.json")
        refs = app.inputs(app.ev.OUT.parent, False)
        app.audit(data, refs, False)
        for field in ("input", "scales", "energy"):
            old = data["rows"][0][field]
            data["rows"][0][field] = None
            with self.assertRaises(ValueError):
                app.full(data, refs)
            data["rows"][0][field] = old
        data["levels"][0][0][0] ^= 1
        with self.assertRaises(ValueError):
            app.samples(data, refs[0])


if __name__ == "__main__":
    unittest.main()
