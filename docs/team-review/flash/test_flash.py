"""Offline audit of the frozen selection and counterexamples to common checks."""

import copy
import json
import unittest

import flash_check as check
import flash_plan as plan


class TestScope(unittest.TestCase):
    def test_stratification(self):
        samples = json.loads((plan.HERE / "flash.json").read_bytes())["rows"]
        for sample in samples:
            case = sample["case"]
            cycles = plan.schedule(case)
            self.assertEqual(len(cycles), 10)
            for (seed, fwd), (reverse, back) in zip(
                cycles[:5], reversed(cycles[5:]), strict=True
            ):
                self.assertEqual(seed, reverse)
                self.assertEqual(fwd, back[::-1])
                self.assertCountEqual(fwd, plan.timed(case))

    def test_capacity(self):
        c = {"shape": [1, 64, 4096, 8, 8, 192, 192], "mask": "dense"}
        sizes = plan.methods(c)
        self.assertEqual(sizes["hf_stock"]["bytes"], 98304)
        self.assertEqual(
            {k for k, v in sizes.items() if v["bytes"] > plan.BUDGET},
            {"tile_64x128", "tile_128x128"},
        )

    def test_corruptions(self):
        doc = json.loads((plan.HERE / "flash.json").read_bytes())
        check.summarize(doc)
        edits = [
            lambda r: r[0]["proof"][0]["methods"]["hf_stock"].update(changed_output=1),
            lambda r: r[0]["proof"][0]["methods"]["hf_stock"].update(
                replays=["0" * 64] * 2
            ),
            lambda r: r[0]["proof"][0]["methods"]["hf_stock"].update(relative_l2=0.1),
            lambda r: r[0]["proof"][0]["methods"].pop("dao_full"),
            lambda r: r[0]["proof"].pop(),
            lambda r: r[1]["timing"]["rows"][-1]["order"].reverse(),
            lambda r: r[0]["timing"]["rows"][0]["after"].update(hf_stock="a" * 64),
            lambda r: r[-1]["timing"]["rows"][0]["elapsed_ns"].update(hf_stock=0),
            lambda r: r[-1]["timing"].update(replays=0),
            lambda r: r[0]["case"]["shape"].__setitem__(-1, 256),
            lambda r: r[-1]["proof"][0]["methods"].update(tile_128x128={}),
            lambda r: r[-1]["proof"][0].update(qkv=r[-1]["proof"][1]["qkv"]),
            lambda r: r.reverse(),
        ]
        for i, mutate in enumerate(edits):
            with self.subTest(index=i):
                copy_doc = copy.deepcopy(doc)
                mutate(copy_doc["rows"])
                del copy_doc["verified"]
                copy_doc["verified"] = plan.digest(copy_doc)
                with self.assertRaises(ValueError):
                    check.summarize(copy_doc)


if __name__ == "__main__":
    unittest.main()
