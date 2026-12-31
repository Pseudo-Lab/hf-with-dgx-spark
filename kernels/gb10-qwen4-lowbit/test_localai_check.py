"""Warm medians, paired output matches and process history for the GB10 panel."""

import copy
import unittest

import localai_check as c


def arm(base):
    h = ["1" * 64, "2" * 64]
    return {
        pair: [[[v, v, v, v], h[:]] for v in (9999, base + 1, base + 2, base + 3)]
        for pair in c.PAIRS
    }


class Local(unittest.TestCase):
    def test_exclude_initial(self):
        data = {"release": arm(2), "master": arm(5)}
        data["master"]["a"][0][1] = ["0" * 64] * 2
        data["master"]["b"][2][1].reverse()
        row = c.cell_summary(data, 2)
        self.assertEqual(row["release"]["ttft_ms"], 4)
        self.assertEqual(row["master"]["aggregate_tps"], 7)
        self.assertEqual((row["matches"], row["pairs"]), (10, 12))
        self.assertEqual(c.stats([[i + 1] * 4 for i in range(6)])["prefill_tps"], 3.5)

    def test_bad_data(self):
        data = {tag: arm(i) for i, tag in enumerate(c.ARMS)}
        for change in (
            lambda x: x.pop("a"),
            lambda x: x["a"].pop(),
            lambda x: x["a"][0][1].pop(),
            lambda x: x["a"][1][0].__setitem__(0, True),
            lambda x: x["a"][2][0].__setitem__(3, float("nan")),
            lambda x: x["a"][3][1].__setitem__(0, "broken"),
        ):
            bad = copy.deepcopy(data)
            change(bad["release"])
            with self.assertRaises(ValueError):
                c.cell_summary(bad, 2)

    def test_inputs(self):
        self.assertEqual(len(c.file_hashes()), 20)
        self.assertEqual(len(set(map(c.key, c.ALL))), 6)
        self.assertEqual(sum(w for w, *_ in c.CELLS) * 6, 90)
        with self.assertRaises(ValueError):
            c.audit({"upstream": c.PIN})
        with self.assertRaises(ValueError):
            c.aggregate({"upstream": c.PIN, "workloads": {}})


if __name__ == "__main__":
    unittest.main()
