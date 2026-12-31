"""Check that ranking uses the intended measurements, labels and clock type."""

import copy
import json
import unittest

import spark_vllm as v


class TestUpdatedPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = v.s.frozen()
        cls.previous, cls.archive = v.earlier(cls.base)
        cls.addition = json.loads((v.DEST / "alssndr0.json").read_bytes())
        cls.data, cls.full, cls.results = v.rebuild(cls.addition, cls.archive, cls.base)

    def test_preserve_readings(self):
        current = {r["id"]: r for r in self.data["runs"]}
        self.assertEqual(len(current), 82)
        for r in self.previous["runs"]:
            uid = r["id"]
            expected = r | {"selected": False} if uid == v.PREV else r
            self.assertEqual(current[uid], expected)
            self.assertEqual(self.archive["reads"][uid], self.full["reads"][uid])
        self.assertEqual(self.results["active"], 18)
        self.assertFalse(v.s.primary(current[v.PREV]))
        self.assertTrue(v.s.primary(current[v.NEW]))
        self.assertNotEqual(current[v.NEW]["comparison"], current[v.PREV]["comparison"])
        view = v.u.html(self.data, self.full).decode()
        self.assertIn("공개 기록 82건", view)
        self.assertIn("새 기록 7건", view)
        self.assertIn(v.SHA, view)

    def test_which_metric(self):
        sample = self.results["concurrency"]
        self.assertEqual(
            [sample[k]["rank"] for k in ("1", "2", "4", "8")], [6, 3, 2, 1]
        )
        self.assertEqual(sample["8"]["median"], 482.223)
        self.assertEqual(sample["8"]["range"], [460.269, 509.485])
        self.assertEqual(sample["8"]["other_median"], 472.372)
        self.assertEqual(sample["8"]["same_input_lengths"], 24)
        for group in self.results["prefill"].values():
            self.assertEqual((group["rank"], group["visible"]), (7, 15))
        self.assertEqual(self.results["prefill"]["32768"]["cached"], [32256] * 3)
        good = self.results["quality"]
        self.assertEqual((len(good[v.NEW]), len(good[v.OTHER])), (9, 11))
        self.assertTrue(set(good[v.NEW]) < set(good[v.OTHER]))

    def test_edits(self):
        for mutate in (
            lambda r: r["run"].update(selected=1),
            lambda r: r["run"].update(id=v.PREV),
            lambda r: r["run"]["concurrency"]["8"].update(rate=509.485),
            lambda r: r["run"]["concurrency"]["4"]["input_tokens"].pop(),
            lambda r: r["run"]["passed"].append(4),
            lambda r: r["reads"]["32768"]["cold"].update(cached_tokens=[False] * 3),
            lambda r: r["reads"]["8192"]["warm_replay"].update(ttft_s=0.073),
        ):
            delta = copy.deepcopy(self.addition)
            mutate(delta)
            with self.assertRaises(ValueError):
                v.rebuild(delta, self.archive, self.base)


if __name__ == "__main__":
    unittest.main()
