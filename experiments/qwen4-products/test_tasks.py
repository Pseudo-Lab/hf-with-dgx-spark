"""Run without weights, GPU, browser or internet."""

import unittest

import rubric
import tasks


class Contracts(unittest.TestCase):
    def test_document_preserves_source(self):
        doc = '<!DOCTYPE html>\r\n<html lang="ko">\n<script>let n=23;</script>\n</html>'
        for source in (doc, "   " + doc, "설명\n```html\n" + doc + "\n```", doc + doc):
            self.assertEqual(tasks.extract(source), doc)
        self.assertEqual(tasks.extract("<html>ok</html>"), "<html>ok</html>")
        for partial in (
            "",
            doc[:-1],
            "<script>hello</script>",
            "<htmlish>missing</html>",
        ):
            self.assertIsNone(tasks.extract(partial))

    def test_change_and_one_repair(self):
        for case in tasks.CASES:
            v1 = tasks.prompt(case)
            self.assertIn(tasks.BRIEFS[case], v1)
            self.assertNotIn(tasks.CHANGES[case], v1)
            v2 = tasks.prompt(case, 2, "alpha")
            self.assertIn(tasks.CHANGES[case], v2)
            self.assertIn("alpha", v2)
            self.assertNotIn("정답은", v2)
            v3 = tasks.prompt(case, 3, "beta", ["missing"])
            self.assertIn("beta", v3)
            self.assertIn("missing", v3)
            self.assertNotIn("alpha", v3)
            for turn, prior, notes in [
                (1, "app", ()),
                (2, None, ()),
                (2, "app", ["fail"]),
                (3, "app", ()),
                (4, "app", ["fail"]),
            ]:
                with self.assertRaises(ValueError):
                    tasks.prompt(case, turn, prior, notes)

    def test_rubric(self):
        for case in tasks.CASES:
            for turn, n in [(1, 14), (2, 17), (3, 17)]:
                items = rubric.rubric(case, turn)
                self.assertEqual(len(items), n)
                perfect = dict.fromkeys(items, True)
                self.assertTrue(rubric.release(case, turn, perfect))
                self.assertEqual(
                    rubric.feedback(case, turn, perfect | {"delete": False}),
                    [items["delete"]],
                )
                for wrong in ({}, perfect | {"score": True}, perfect | {"delete": 1}):
                    with self.assertRaises(ValueError):
                        rubric.feedback(case, turn, wrong)

    def test_feedback_independent_of_user_data(self):
        for case in tasks.CASES:
            items = rubric.rubric(case, 2)
            failed = dict.fromkeys(reversed(items), False)
            self.assertEqual(rubric.feedback(case, 2, failed), list(items.values()))


if __name__ == "__main__":
    unittest.main()
