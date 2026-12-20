"""Reject changed stopping criteria and a shifted starting point."""

import copy
import unittest

import dual_long_check as app


class Long(unittest.TestCase):
    def test_fixed(self):
        base = app.ev.read(app.dual.OUT / "fit.json")
        old = base["sets"][app.NAME]
        record = {
            "trace": old["trace"],
            "levels": base["levels"],
            "fixed": True,
            "end": 512,
            "step": 512,
            "digests": dict.fromkeys(
                ["prefix", "end", "next", app.NAME], old["digest"]
            ),
        }
        self.assertEqual(app.selection(record, base), 0.0)
        for field, value in (
            ("fixed", False),
            ("end", 513),
            ("step", 448),
            ("levels", base["levels"][:-1]),
        ):
            with self.assertRaises(ValueError):
                app.selection(record | {field: value}, base)
        for key in record["digests"]:
            with self.assertRaises(ValueError):
                app.selection(
                    record | {"digests": record["digests"] | {key: "a" * 64}}, base
                )
        modified = copy.deepcopy(record)
        modified["trace"][2][1] *= 1.01
        with self.assertRaises(ValueError):
            app.selection(modified, base)


if __name__ == "__main__":
    unittest.main()
