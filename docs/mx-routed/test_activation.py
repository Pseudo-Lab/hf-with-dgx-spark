"""Test the activation audit on both outcomes and inconsistent inputs."""

import copy
import unittest

import activation_check as a
from test_fresh import ITEM, fixture


def case(correct):
    x = fixture()["answer"]
    if not correct:
        x.update(letter="B", output="a" * 64, logits="b" * 64, correct=False)
    return x


class Test(unittest.TestCase):
    def test_directions(self):
        arms = [[case(bool(i & (1 << shift))) for i in range(8)] for shift in (2, 1, 0)]
        result = a.compare(*arms)
        self.assertEqual(set(result["bf_a4_a16"].values()), {1})
        self.assertEqual(result["changes"]["gains"], 2)
        self.assertEqual(result["changes"]["losses"], 2)
        self.assertEqual(result["changes"]["same_ids"], 4)
        arms[1][3]["input"] = "c" * 64
        with self.assertRaises(ValueError):
            a.compare(*arms)

    def test_proof(self):
        src = case(True)
        self.assertEqual(a.proof(src, ITEM)[1], {"A"})
        for k, v in (
            ("tokens", True),
            ("eos", False),
            ("first", "D"),
            ("output", "e" * 64),
            ("letter", "other"),
            ("choice_correct", False),
            ("input", "b" * 64),
            ("letters", [1.0] * 3 + [float("nan")]),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                a.proof({**src, k: v}, ITEM)
        damaged = copy.deepcopy(src)
        damaged["cache"]["tail"]["elements"] -= 1
        with self.assertRaises(ValueError):
            a.proof(damaged, ITEM)

    def test_restricted_grading(self):
        rows = [
            case(True),
            case(False),
            {**case(False), "letter": "other"},
            {**case(True), "choice_correct": False},
            {**case(False), "choice_correct": False},
        ]
        self.assertEqual(
            a.grading(rows),
            {
                "correct_to_unreadable": 1,
                "correct_to_wrong_letter": 1,
                "wrong_to_correct": 1,
            },
        )

    def test_reference(self):
        x = case(True)
        y = copy.deepcopy(x)
        y["logits"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "FP4 projection"):
            a.summarize({"expanded4": [x]}, [x], [y], [ITEM], None)


if __name__ == "__main__":
    unittest.main()
