"""Check three-way overlaps and reject reordered questions."""

import unittest

import expert_overlap as overlap


def make():
    return {
        mode: [
            {"task": "kmmlu", "ids_sha256": "p", "output_sha256": "a", "correct": True},
            {
                "task": "en",
                "ids_sha256": "s",
                "output_sha256": mode,
                "correct": idx != 1,
            },
        ]
        for idx, mode in enumerate(overlap.MODES)
    }


class Overlap(unittest.TestCase):
    def test_masks(self):
        values = overlap.agreement(make())
        self.assertEqual(
            values["all"], {"patterns": {"111": 1, "101": 1}, "same_output": 1}
        )
        self.assertEqual(values["kmmlu"]["same_output"], 1)
        self.assertEqual(values["en"]["patterns"], {"101": 1})

    def test_corruption(self):
        for key, bad in (("ids_sha256", "x"), ("task", "ko"), ("correct", False)):
            d = make()
            d["joint"][0][key] = bad
            with self.assertRaises(ValueError):
                overlap.agreement(d)
        d = make()
        with self.assertRaises(ValueError):
            overlap.agreement(dict(reversed(d.items())))
        d["joint"].pop()
        with self.assertRaises(ValueError):
            overlap.agreement(d)


if __name__ == "__main__":
    unittest.main()
