"""Reject a timing without the expected fitter, CPU control and word stream."""

import copy
import unittest

import evidence as ev
import lane_time as check


class Timing(unittest.TestCase):
    def test_control(self):
        record = ev.read(check.OUT)
        anchor = ev.read(check.short.EXPANDED / "fit.json")
        self.assertEqual(len(check.check(record, anchor, git=False)), 6)

        def reject(fn):
            d = copy.deepcopy(record)
            del d["verified"]
            fn(d)
            d["verified"] = ev.fingerprint(d)
            with self.assertRaises(ValueError):
                check.check(d, anchor, git=False)

        reject(lambda d: d["trials"].pop())
        reject(lambda d: d.update(cpu_features=False))
        reject(lambda d: d["trials"][0].update(method="neon"))
        reject(lambda d: d["trials"][0].update(ns=True))
        for key in ("fit", "words", "stdout"):
            reject(lambda d, k=key: d["trials"][2].update({k: "0" * 64}))


if __name__ == "__main__":
    unittest.main()
