"""Guard the equal-prefix analysis and the graded comparison."""

import copy
import unittest

import quality_audit as audit


class PairedGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = audit.ev.read(audit.trial.PANEL)
        cls.folder = audit.probe.DEFAULT
        cls.trace = audit.ev.read(cls.folder / "trace.json")

    def setUp(self):
        self.candidate = audit.ev.read(self.folder / "ordinary.json")["quality"]
        self.base = copy.deepcopy(self.ref["results"])

    def test_correct(self):
        audit.setup(self.candidate, "ordinary", self.trace, self.ref)
        audit.prefixes(
            self.candidate["results"], self.base, self.candidate["common_prefix"]
        )

    def test_sentences_do_not_count_as_labels(self):
        before = [
            {
                "length": 4,
                "correct": ok,
                "output_sha256": "a",
                "logits_sha256": "b",
                "eos": True,
            }
            for ok in (True, True, False, False, True)
        ]
        after = copy.deepcopy(before)
        for row in after[1:]:
            row.update(output_sha256="z", logits_sha256="x")
        after[-1]["correct"] = False
        after[2]["correct"] = True
        row = audit.describe(after, before, [4, 0, 1, 2, 3])
        for field in (
            "same_output",
            "gained",
            "lost",
            "both_wrong_changed",
            "both_correct_changed",
            "first_token_changes",
        ):
            self.assertEqual(row[field], 1)

    def test_diagnostic(self):
        candidate = copy.deepcopy(self.base)
        row = next(i for i, x in enumerate(self.base) if x["task"] == "kmmlu")
        self.base[row]["option_logits"] = [1.0, 1.0, 0.0, 0.0]
        candidate[row]["option_logits"] = [0.0, 2.0, 0.0, 0.0]
        result = audit.sensitivity(candidate, self.base)
        bins = result["kmmlu"]["margins"]
        self.assertEqual(sum(x["questions"] for x in bins.values()), 250)
        self.assertEqual(bins["tie"]["top_letter_changed"], 1)
        self.assertEqual(sum(x["grade_changed"] for x in bins.values()), 0)
        for task in ("ko", "en"):
            self.assertFalse(any(result[task]["lost"].values()))
            self.assertFalse(any(result[task]["gained"].values()))

    def test_flips(self):
        candidate = copy.deepcopy(self.base)
        for task in ("ko", "en"):
            ex = [x for x in candidate if x["task"] == task and x["correct"]]
            for x in ex[:3]:
                x.update(correct=False, eos=True, tagged=True, last_number=False)
            ex[0].update(tagged=False, last_number=True)
            ex[1].update(eos=False)
        result = audit.sensitivity(candidate, self.base)
        for task in ("ko", "en"):
            self.assertEqual(
                result[task]["lost"],
                {
                    "incomplete": 1,
                    "missing_format": 1,
                    "wrong_tagged_value": 1,
                    "last_number_correct": 1,
                },
            )

    def test_incomplete_traces(self):
        self.candidate["fixed"] = "a" * 64
        with self.assertRaises(ValueError):
            audit.setup(self.candidate, "ordinary", self.trace, self.ref)

    def test_gate_not_used(self):
        self.candidate["calls"]["host"] -= 1
        with self.assertRaises(ValueError):
            audit.setup(self.candidate, "ordinary", self.trace, self.ref)

    def test_prefix(self):
        self.candidate["common_prefix"][0] = 385
        with self.assertRaises(ValueError):
            audit.prefixes(
                self.candidate["results"], self.base, self.candidate["common_prefix"]
            )

    def test_changed_prefix_after_eos(self):
        rows = copy.deepcopy(self.base)
        rows[0]["output_sha256"] = "9" * 64
        with self.assertRaises(ValueError):
            audit.prefixes(rows, self.base, [x["length"] for x in self.base])

    def test_changed_logits(self):
        run = audit.ev.read(self.folder / "ordered.json")["quality"]
        run["results"][0]["logits_sha256"] = "e" * 64
        with self.assertRaises(ValueError):
            audit.grades("ordered", run, self.ref)

    def test_mismatched_grade(self):
        rows = copy.deepcopy(self.base)
        rows[0]["correct"] = not rows[0]["correct"]
        with self.assertRaises(ValueError):
            audit.prefixes(rows, self.base, [x["length"] for x in self.base])


if __name__ == "__main__":
    unittest.main()
