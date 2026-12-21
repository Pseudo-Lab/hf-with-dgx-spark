"""Small CPU controls for the real attention panel."""

import copy
import unittest
from collections import Counter
from itertools import pairwise, permutations

import check_hf_value_tiles as q


def example(n=32768, turn=0):
    chosen = q.selected(n)
    layers = [
        {
            "layer": layer,
            "selected": chosen + "8",
            "order": q.order(i + turn),
            "mask": "1" * 64,
            "out": "2" * 64,
            "ms": {
                k: [8.0, 4.0, 24.0, 12.0]
                if k.endswith("8")
                else [16.0, 8.0, 48.0, 24.0]
                for k in q.NAMES
            },
        }
        for i, layer in enumerate(q.masks.LAYERS)
    ]
    return {
        "layers": layers,
        "original": {chosen: 10},
        "candidate": {chosen + "8": 10},
        "baseline": "3" * 64,
    }


class TileTest(unittest.TestCase):
    def test_order(self):
        for i in range(25):
            trial = q.order(i)
            self.assertTrue(all(set(row) == set(q.NAMES) for row in trial))
            self.assertTrue(
                all(set(col) == set(q.NAMES) for col in zip(*trial, strict=True))
            )
            self.assertEqual(
                Counter(x for row in trial for x in pairwise(row)),
                Counter(permutations(q.NAMES, 2)),
            )

    def test_choice(self):
        self.assertEqual(len(q.EXTENT), 15)
        for index, n in enumerate(q.EXTENT.values()):
            result = q.summarize(example(n, index), n, index)
            self.assertEqual(
                result["selected"], "attend_pairs8" if n >= 30720 else "attend_bands8"
            )
            self.assertEqual(result["ratio"], 2.0)
            self.assertEqual(result["wins"], 10)
            self.assertEqual(result["ms"][result["selected"]], 100.0)

    def test_changed(self):
        original = example()
        for bad in (None, 0, -3.0, True, float("nan"), float("inf")):
            row = copy.deepcopy(original)
            row["layers"][9]["ms"][q.NAMES[-1]][3] = bad
            with self.assertRaises(ValueError):
                q.summarize(row, 32768, 0)
        for mutate in (
            lambda x: x["layers"].pop(),
            lambda x: x["layers"].reverse(),
            lambda x: x["layers"][0]["order"][0].reverse(),
            lambda x: x["layers"][2]["ms"].pop(q.NAMES[-1]),
            lambda x: x["layers"][2].update(selected="attend_pairs"),
            lambda x: x["layers"][3].update(mask="no"),
            lambda x: x["layers"][4].update(out="0" * 63),
            lambda x: x["candidate"].update(attend_pairs8=9),
            lambda x: x["original"].update(attend_pairs8=1),
        ):
            row = copy.deepcopy(original)
            mutate(row)
            with self.assertRaises(ValueError):
                q.summarize(row, 32768, 0)


if __name__ == "__main__":
    unittest.main()
