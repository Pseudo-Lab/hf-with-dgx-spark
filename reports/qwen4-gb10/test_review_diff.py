"""Review pages should partition even a long diff without reading the worktree."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import review_diff as diff


class Review(unittest.TestCase):
    def test_partition(self):
        p = "kernels/gb10-qwen4-lowbit/"
        names = {
            "README.md": "project",
            "docs/benchmark-output.diff": "hf",
            "reports/qwen4-gb10/gb10-01/s/r.json": "records",
            "reports/qwen4-gb10/gb10-011/demo": "reports",
            "kernels/gb10-qwen4-attention/src/lib.rs": "attention",
            p + "benchmarks/tiles.py": "hf",
            p + "torch-ext/device.ptx": "ptx",
            p + "src/w3.rs": "decode",
            p + "test_round.py": "tests",
            p + "sample.py": "studies",
        }
        for name, key in names.items():
            self.assertEqual(diff.area(name), key)
        paths = [*names, *(p + f"src/{i}.rs" for i in range(diff.SIZE * 2))]
        groups = diff.pages(reversed(paths))
        self.assertEqual(list(map(len, groups["decode"])), [diff.SIZE, diff.SIZE, 1])
        self.assertCountEqual(
            paths, (v for rows in groups.values() for page in rows for v in page)
        )
        self.assertEqual(diff.pages([]), {})

    def test_options(self):
        with patch.object(diff, "git") as git, redirect_stderr(StringIO()):
            for args in (
                ["--since", "--all"],
                ["--diff"],
                ["--area", "hf", "--diff"],
                ["--page", "1"],
                ["--area", "hf", "--page", "0"],
            ):
                with self.assertRaises(SystemExit):
                    diff.main(args)
            git.assert_not_called()

    def test_filter(self):
        with (
            patch.object(
                diff,
                "git",
                side_effect=[b"3" * 40, b"4" * 40, b"docs/a[0]\0docs/a0\0README.md\0"],
            ),
            redirect_stdout(StringIO()) as log,
        ):
            diff.main(["--contains", "[0]"])
        self.assertIn("1 files", log.getvalue())
        self.assertIn("hf ", log.getvalue())
        self.assertNotIn("project", log.getvalue())

    def test_page(self):
        base, head = "3" * 40, "4" * 40
        names = ["docs/one", "docs/name *", "docs/z\nfile", "docs/zweite", "README.md"]
        listing = ("\0".join(names) + "\0").encode()
        with patch.object(
            diff, "git", side_effect=[base.encode(), head.encode(), listing, None]
        ) as git:
            diff.main(["--area", "hf", "--page", "1", "--diff"])
            args = git.call_args.args
            self.assertEqual(args[-7:], (base, head, "--", *sorted(names[:4])))
            self.assertIn("--no-ext-diff", args)
            self.assertIn("--no-textconv", args)
        with (
            patch.object(
                diff, "git", side_effect=[base.encode(), head.encode(), listing]
            ),
            redirect_stdout(StringIO()) as log,
        ):
            diff.main(["--area", "hf"])
            self.assertIn("'docs/z\\nfile'", log.getvalue())
        with (
            patch.object(
                diff, "git", side_effect=[base.encode(), head.encode(), listing]
            ),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            diff.main(["--area", "hf", "--page", "2"])


if __name__ == "__main__":
    unittest.main()
