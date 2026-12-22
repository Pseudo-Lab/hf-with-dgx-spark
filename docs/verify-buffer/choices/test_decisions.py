"""Make sure both observed shortcomings and successful controls remain visible."""

import copy
import json
import unittest

import decisions as d


class Results(unittest.TestCase):
    def test_meta(self):
        self.assertEqual(len(list(d.expected())), 20)
        self.assertEqual(len(d.prior.PUBLISHED), 4)

    def test_rollout(self):
        for name in ("release", "main"):
            release = name == "release"
            src = json.loads((d.HERE / (name + ".json")).read_bytes())
            result = list(d.rollout(src, release))
            self.assertTrue(all(ok == n == 16 for _, hook, ok, n in result if hook))
            if not release:
                self.assertIn(("explicit", False, 6, 16), result)
            for mode in src["results"]:
                for index in (1, 2, 3, 4, 5):
                    altered = copy.deepcopy(src)
                    altered["results"][mode][6][index] = None
                    with self.assertRaises(ValueError):
                        list(d.rollout(altered, release))
            altered = copy.deepcopy(src)
            altered["torch"] = "2.14.1+cu130"
            with self.assertRaises(ValueError):
                list(d.rollout(altered, release))

    def test_verdict_changes(self):
        for device in ("cpu", "cuda"):
            src = json.loads((d.HERE / ("eval-" + device + ".json")).read_bytes())
            self.assertEqual(d.audit(src, device), [14, 17, 20])
            actions = [
                lambda x: x.update(explicit=x["candidate"]),
                lambda x: x.update(runner="f" * 64),
                lambda x: x["checks"][-1].__setitem__(3, "reject"),
                lambda x: x["checks"][0].__setitem__(-1, "reject"),
                lambda x: x["assembly"][-1].update(output_calls=2),
                lambda x: x["assembly"][0].update(output_calls=1),
                lambda x: x["explicit_trace"].pop(),
                lambda x: x["candidate_trace"][2].update(released=[False]),
                lambda x: x["explicit_trace"][0]["events"].reverse(),
            ]
            if device == "cpu":
                actions.extend(
                    [
                        lambda x: x["explicit_public"].pop(),
                        lambda x: x["candidate_public"][1].__setitem__(4, "pass"),
                    ]
                )
            for i, action in enumerate(actions):
                with self.subTest(device=device, mutation=i):
                    doc = copy.deepcopy(src)
                    action(doc)
                    with self.assertRaises(ValueError):
                        d.audit(doc, device)


if __name__ == "__main__":
    unittest.main()
