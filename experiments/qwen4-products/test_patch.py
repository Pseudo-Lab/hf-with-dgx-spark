"""Exercise patch boundaries without a GPU, network or browser."""

import unittest

import patch_plan as p
import patch_work as w

SAMPLE = "<!doctype html>\n<html>\n<p>한글</p>\n<div>\n<div>\n</html>"


def block(old, new):
    return (
        "<<<<<<< SEARCH\n"
        + old
        + "\n=======\n"
        + (new + "\n" if new else "")
        + ">>>>>>> REPLACE"
    )


class StrictEdits(unittest.TestCase):
    def test_two_reversed_changes_refer_to_original(self):
        change = (
            block("<p>한글</p>", "<p>변경</p>\n<br>")
            + "\n\n"
            + block("<html>", '<html lang="ko">')
        )
        actual, check = p.apply(SAMPLE, change, "patch")
        self.assertEqual(
            actual,
            '<!doctype html>\n<html lang="ko">\n<p>변경</p>\n<br>\n<div>\n<div>\n</html>',
        )
        self.assertIsNone(check["error"])
        self.assertEqual(
            check["edits"],
            [
                {"start": 2, "removed": 1, "added": 1},
                {"start": 3, "removed": 1, "added": 2},
            ],
        )
        self.assertEqual(p.apply(SAMPLE, actual, "file")[1]["sha256"], check["sha256"])

    def test_delete(self):
        action = block("<div>\n<div>", "")
        self.assertEqual(
            p.apply(SAMPLE, action, "patch")[0], SAMPLE.replace("<div>\n", "")
        )
        self.assertEqual(
            p.apply(SAMPLE, "~~~diff\n" + action + "\n~~~", "patch")[0],
            SAMPLE.replace("<div>\n", ""),
        )

    def test_fail_closed(self):
        inner = block("<p>한글</p>", "changed")
        for payload, reason in [
            (block("<div>", "one"), "unique"),
            (block("한글", "one"), "unique"),
            (block(" <html>", "x"), "unique"),
            (block("<html>", "<html>"), "empty"),
            (inner + "\n" + inner, "overlap"),
            (inner + "\n" + block("changed", "fallback"), "unique"),
            (inner + "\nextra text", "opening"),
            (inner.removesuffix(">>>>>>> REPLACE"), "closing"),
            (block("</html>", ""), "document"),
        ]:
            with self.subTest(reason=reason):
                actual, status = p.apply(SAMPLE, payload, "patch")
                self.assertIsNone(actual)
                self.assertEqual(status, {"error": reason, "sha256": None, "edits": []})

    def test_file_contract(self):
        result = SAMPLE.replace("한글", "수정")
        self.assertEqual(p.apply(SAMPLE, result, "file")[0], result)
        self.assertEqual(
            p.apply(SAMPLE, "~~~html\n" + result + "\n~~~\n", "file")[0], result
        )
        for payload in (
            SAMPLE,
            result + " explanation",
            "note\n" + result,
            result + result,
            "",
            result[:-3],
        ):
            self.assertIsNone(p.apply(SAMPLE, payload, "file")[0])

    def test_seconds(self):
        self.assertTrue(w.displayed("기능\t213.393170961\t12.95", "213.393170961"))
        self.assertFalse(w.displayed("실험 213.39 12.95", "213.393170961"))
        self.assertFalse(w.displayed("실험 1213.39", "213.39"))

    def test_counterbalanced_sequence(self):
        self.assertEqual(set(p.ORDER), {(a, b) for a in p.CASES for b in p.WAYS})
        self.assertEqual([b for _, b in p.ORDER], ["file", "patch", "file", "patch"])
        self.assertEqual([a for a, _ in p.ORDER], ["bench", "stock", "stock", "bench"])


if __name__ == "__main__":
    unittest.main()
