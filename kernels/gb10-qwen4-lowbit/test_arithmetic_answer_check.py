import unittest
from copy import deepcopy

import arithmetic_answer_check as c


def row(ids, text):
    return {"id": ids[0], "text": text, "ids": ids, "proof": {"eos": ids[-1] == 248046}}


class AnswerTest(unittest.TestCase):
    def test_scoring(self):
        for ids, text, expect in [
            ([21, 17, 248046], "62", "strict"),
            (
                [19, 18, 478, 220, 16, 24, 283, 2972, 21, 17, 332, 248046],
                "43 + 19 = **62**",
                "expression",
            ),
            ([16, 24, 248046], "19", "wrong"),
            ([21, 17], "62", "unparsed"),
            ([15, 248046], "0 = 62", "unparsed"),
        ]:
            self.assertEqual(c.score(row(ids, text)), expect)
        with self.assertRaisesRegex(ValueError, "Exact digit"):
            c.score(row([21, 17, 248046], "63"))

    def test_late(self):
        source = row([16, 24, 248046], "19")
        test = {
            "a": source,
            "b": row([16, 18, 248046], "13"),
            "c": row([21, 17, 248046], "62"),
        }
        group = c.group(source, test)
        self.assertEqual(group["changed_first"], ["c"])
        self.assertEqual(group["changed_later"], ["b"])
        self.assertEqual(group["correct"], ["c"])

    def test_anchor_and_cache(self):
        a, b = c.swap.MODELS
        x = row([16, 24, 248046], "19")
        refs = {k: {"serial": [x] * 34} for k in (a, b)}
        rows = {c.swap.label(i): deepcopy(x) for i in (0, c.swap.ALL)}
        c.endpoints(rows, refs)
        rows[c.swap.label(c.swap.ALL)]["proof"]["cache"] = {}
        with self.assertRaisesRegex(ValueError, "Endpoint"):
            c.endpoints(rows, refs)

    def test_early_eos(self):
        x = row([16, 248046, 24, 248046], "19")
        x["proof"].update(tokens=4, output=c.swap.arithmetic.digest(x["ids"]))
        x["first_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Invalid first"):
            c.answer(x, {"id": 16, "digest": x["first_sha256"]})


if __name__ == "__main__":
    unittest.main()
