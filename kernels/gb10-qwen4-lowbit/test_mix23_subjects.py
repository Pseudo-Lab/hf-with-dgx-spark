"""Reject duplicated IDs and check paired outcomes independent of the model runner."""

import copy
import unittest

import mix23_subjects as c


class Subjects(unittest.TestCase):
    def test_probability(self):
        self.assertEqual(c.exact(0, 0), 1)
        self.assertEqual(c.exact(1, 1), 1)
        self.assertEqual(c.exact(2, 10), 158 / 4096)
        self.assertEqual(c.exact(10, 2), c.exact(2, 10))
        for x in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                c.exact(x, 2)
        raw = [{"p": x} for x in (0.4, 0.001, 0.8, 0.4)]
        c.holm(raw)
        self.assertEqual([r["holm"] for r in raw], [1, 0.004, 1, 1])
        raw = [{"p": x} for x in (0.04, 0.01, 0.04, 0.02)]
        c.holm(raw)
        self.assertEqual([r["holm"] for r in raw], [0.08, 0.04, 0.08, 0.06])

    def test_panel(self):
        def load(k):
            data = c.ev.read(c.OUT / (k + ".json"))
            return [x["result"] for x in data["passes"][0]["answers"]]

        x, y = load("mix2"), load("mix3")
        groups = c.compare(x, y)
        math = groups["math"]
        self.assertEqual(math["correct"], [20, 12])
        self.assertEqual(math["choice"], [21, 14])
        self.assertEqual(math["p"], c.exact(2, 10))
        self.assertEqual(sum(len(v["lost"]) for v in groups.values()), 26)
        self.assertEqual(sum(len(v["gained"]) for v in groups.values()), 22)
        self.assertEqual(sum(v["same"] for v in groups.values()), 208)
        for a, b in (
            (x, y[1:]),
            (x, list(reversed(y))),
            (x[:-1] + x[:1], y[:-1] + y[:1]),
        ):
            with self.assertRaises(ValueError):
                c.compare(a, b)
        changed = copy.deepcopy(y)
        changed[0]["ids_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            c.compare(x, changed)


if __name__ == "__main__":
    unittest.main()
