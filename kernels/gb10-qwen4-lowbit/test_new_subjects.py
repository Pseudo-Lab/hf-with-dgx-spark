"""Guard against duplicate or reordered independent evaluation items."""

import unittest
from copy import deepcopy

import new_subjects as s


def problem(text):
    return {"question": text, "A": "1", "B": "2", "C": "3", "D": "4"}


class Selection(unittest.TestCase):
    def test_replacement(self):
        data = [problem(x) for x in ("A", "Ａ", "K", "K ", "R", "", "Q", "T")]
        data[4]["A"] = "2"
        used = {"a"}
        indices = s.pick(data, "example", used, 3)
        self.assertEqual(len(set(indices) & {2, 3}), 1)
        self.assertEqual(indices[-2:], [6, 7])
        self.assertEqual(used, {"a", "k", "q", "t"})
        with self.assertRaises(ValueError):
            s.pick(data, "example", used, 1)

    def test_content(self):
        d = s.ev.read(s.PLAN)
        self.assertEqual(len(s.validate(d)), 1000)
        for key, value in (
            ("seed", "different"),
            ("revision", "main"),
            ("limit", 8),
            ("arms", list(reversed(s.ARMS))),
        ):
            with self.assertRaises(ValueError):
                s.validate(d | {key: value})
        other = deepcopy(d)
        other["items"][0], other["items"][1] = other["items"][1], other["items"][0]
        with self.assertRaises(ValueError):
            s.validate(other)

    def test_labels_do_not_enter_selection(self):
        data = [problem(str(i)) for i in range(100)]
        original = s.pick(data, "demo", set(), 25)
        for row in data:
            row["answer"] = "4"
        self.assertEqual(s.pick(data, "demo", set(), 25), original)


if __name__ == "__main__":
    unittest.main()
