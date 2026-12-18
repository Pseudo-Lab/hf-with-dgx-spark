"""Budget/alias controls that need no model or accelerator."""

import unittest
from types import SimpleNamespace

import blend_plan
import depth14_check as check
from depth14_run import place


class Depth(unittest.TestCase):
    def test_pair(self):
        layouts = [check.recipe(k) for k in ("early14", "late14")]
        for start, data in zip((0, 24), layouts, strict=True):
            bits = blend_plan.widths(data["mask"])
            self.assertEqual(
                [i for i, pair in enumerate(bits) if pair == [4, 4]],
                list(range(start, start + 14)),
            )
            self.assertEqual(bits.count([3, 3]), 26)
            self.assertEqual(data["resident_bytes"], 26_122_424_056)
            self.assertEqual(data["experts"], 13_850_329_088)
        self.assertTrue(
            all(
                (x == 0 or y == 0)
                for x, y in zip(*(d["mask"] for d in layouts), strict=True)
            )
        )

    def test_placement(self):
        def layers(label):
            return [
                SimpleNamespace(mlp=SimpleNamespace(experts=(label, i), shared=label))
                for i in range(40)
            ]

        w3, p4 = layers(3), layers(4)
        for donor, bits in ((p4[:-1], [[4, 4]] * 40), (p4, [[4, 4]] * 39 + [[4, 3]])):
            with self.assertRaises(ValueError):
                place(w3, donor, bits)
            self.assertTrue(all(row.mlp.experts == (3, i) for i, row in enumerate(w3)))
        place(w3, p4, blend_plan.widths(check.recipe("late14")["mask"]))
        for i, row in enumerate(w3):
            self.assertEqual(row.mlp.shared, 3)
            self.assertEqual(row.mlp.experts, (4 if 24 <= i <= 37 else 3, i))
            self.assertEqual(p4[i].mlp.experts, (4, i))

    def test_parents(self):
        refs = {
            "p4": {"cache": check.PARENTS["microscale"], "non_expert": "digest"},
            "w3": {"cache": check.PARENTS["ring-mid"]},
        }
        valid = check.plan(refs)
        self.assertEqual(list(valid["plans"]), ["early14", "late14"])
        refs["w3"]["cache"] = refs["p4"]["cache"]
        with self.assertRaises(ValueError):
            check.plan(refs)


if __name__ == "__main__":
    unittest.main()
