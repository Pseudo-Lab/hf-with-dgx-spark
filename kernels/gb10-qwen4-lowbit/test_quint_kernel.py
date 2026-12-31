"""Reject incomplete sweep orders, missing columns and changed output bytes."""

import unittest

import quint_kernel_check as ck


class Sweep(unittest.TestCase):
    def test_paired(self):
        d = {
            "output": dict.fromkeys(ck.NAMES, "a" * 64),
            "us": [list(range(1, 11))] * 9,
        }
        self.assertEqual(ck.core.times(d, ck.PROFILE), dict.fromkeys(ck.NAMES, 5.5))
        for bad in ({"output": d["output"] | {"q44": "b" * 64}}, {"us": [[1] * 6] * 9}):
            with self.assertRaises(ValueError):
                ck.core.times(d | bad, ck.PROFILE)
        self.assertEqual(ck.PROFILE.order, ck.NAMES + ck.NAMES[::-1])
        self.assertEqual(
            list(ck.PROFILE.warps.values()), [[4, 4], [4, 8], [8, 4], [8, 8]]
        )

    def test_match(self):
        p = {"matrix": 0, "packed": "a", "bf16": "b", "table": "c", "words": "d"}
        old = {
            "input": "x",
            "projections": [p],
            "trials": {k: {"output": {"dual": k}} for k in ("1", "8")},
        }
        row = p | {"packed": "z", "prior": "a"}
        new = old | {
            "projections": [row],
            "trials": {k: {"output": dict.fromkeys(ck.NAMES, k)} for k in ("1", "8")},
        }
        ck.match(new, old)
        for key in row:
            with self.assertRaises(ValueError):
                ck.match(
                    new
                    | {
                        "projections": [
                            row | {key: "a" if key == "packed" else "changed"}
                        ]
                    },
                    old,
                )
        new["trials"]["1"]["output"]["q88"] = "8"
        with self.assertRaises(ValueError):
            ck.match(new, old)


if __name__ == "__main__":
    unittest.main()
