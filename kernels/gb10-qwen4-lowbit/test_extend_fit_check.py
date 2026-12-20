"""Check that neither held-out panel nor a new step can change the stop rule."""

import copy
import os
import unittest
from pathlib import Path

import evidence as ev
import extend_fit_check as check


class Extend(unittest.TestCase):
    def test_selections(self):
        top = Path(os.environ.get("EXTENDED_FIT_ROOT", ev.OUT.parent))
        ref = ev.read(top / "sign128-fit/fit.json")
        panel = top / "extended-fit"
        d = ev.read(panel / "fit.json")
        prior = ev.read(top / "lane-fit/result.json")
        self.assertEqual(
            check.audit(d, prior, ref, git=False), ev.read(panel / "summary.json")
        )
        k = "walsh1282"

        def reject(edit, msg):
            trial = copy.deepcopy(d["sets"][k])
            edit(trial)
            with self.assertRaisesRegex(ValueError, msg):
                check.case(k, trial, ref["sets"][k])

        reject(lambda t: t.update(step=96), "screening")
        reject(lambda t: t["trace"][9].__setitem__(2, 0.0), "training prefix")
        reject(lambda t: t.update(stop=["limit", 391]), "stop")
        reject(lambda t: t.update(rows=t["third"]), "Reused")
        reject(lambda t: t["levels"][1].__setitem__(0, t["levels"][0][0]), "mirrors")
        reject(lambda t: t.update(third_words=t["prior_words"]), "CPU record")
        reject(lambda t: t["prior"][1].__setitem__(0, 1.5), "Different weights")


if __name__ == "__main__":
    unittest.main()
