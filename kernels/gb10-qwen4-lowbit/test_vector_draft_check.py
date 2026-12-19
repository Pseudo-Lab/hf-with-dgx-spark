"""Check graph selection even when all candidate tokens would be rejected."""

import unittest

import vector_draft_check as check


class Verification(unittest.TestCase):
    def test_layout(self):
        for method, widths in check.WIDTHS.items():
            for arm in check.ORDER[:2]:
                names = [x for n in widths for x in check.layout(arm, n)]
                check.validate_capture(names, method, arm)
                self.assertEqual(
                    names.count("gather_vectors"),
                    40 * len(widths) if arm == "vectors" else 0,
                )
                for bad in (
                    names[1:],
                    names[::-1],
                    names + ["w3_up"],
                    ["w3_up"] + names[1:],
                ):
                    if bad != names:
                        with self.assertRaises(ValueError):
                            check.validate_capture(bad, method, arm)

    def test_dispatch(self):
        with self.assertRaises(ValueError):
            check.layout("wrong", 8)
        with self.assertRaises(ValueError):
            check.layout("vectors", 1)
        runs = [{"layout": "vectors", "rows": []}]
        with self.assertRaises(ValueError):
            check.summarize(runs, [], [], "series")


if __name__ == "__main__":
    unittest.main()
