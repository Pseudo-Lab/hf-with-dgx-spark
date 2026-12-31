"""Regression checks for exact sign reflection and weight-only selection."""

import copy
import os
import unittest
from pathlib import Path

import evidence as ev
import walsh_fit_check as audit


class Signs(unittest.TestCase):
    def test_walsh_fit(self):
        self.verify(Path(os.environ.get("WALSH_FIT", audit.OUT)), False)

    def test_sign128_fit(self):
        self.verify(Path(os.environ.get("SIGN128_FIT", audit.EXPANDED)), True)

    def verify(self, folder, expanded):
        d = ev.read(folder / "fit.json")
        prior = ev.read(audit.base.OUT / "result.json")
        self.assertEqual(
            audit.audit(d, prior, git=False, expanded=expanded),
            ev.read(folder / "summary.json"),
        )
        with self.assertRaisesRegex(ValueError, "paired fit"):
            audit.audit(d, prior, git=False, expanded=not expanded)
        for key in audit.EXPANDED_PINS if expanded else audit.PINS:
            original = d["sets"][key]
            for name, error in (
                ("step", "screening"),
                ("levels", "mirror"),
                ("words", "CPU results"),
                ("rows", "matrix"),
            ):
                item = copy.deepcopy(original)
                if name == "step":
                    item[name] = 999
                if name == "levels":
                    item[name][1][0] ^= 0x8000
                if name == "words":
                    item[name] = "0" * 64
                if name == "rows":
                    item[name][-1][3] += 1
                with self.assertRaisesRegex(ValueError, error):
                    audit.validate_one(key, item)


if __name__ == "__main__":
    unittest.main()
