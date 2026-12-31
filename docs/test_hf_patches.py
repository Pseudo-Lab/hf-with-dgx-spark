"""Reject reordered or edited diffs before Git can apply anything."""

import contextlib
import io
import unittest
from unittest.mock import patch

import check_hf_patches as h


class Patches(unittest.TestCase):
    def test_patch_combinations(self):
        for revision, count, paths in (
            (h.STABLE, 11, 22),
            (h.FIRST, 13, 27),
            (h.NEXT, 13, 27),
            (h.MERGED, 13, 27),
            (h.XPU, 13, 27),
            (h.LOGGING, 13, 27),
            (h.CARDS, 13, 27),
            (h.TORCH216, 13, 27),
        ):
            plan = h.plan(revision)
            self.assertEqual(len(set(plan)), count)
            self.assertNotIn("torch-noarch-spelling", plan)
            files = h.paths({p: (h.DOCS / f"{p}.diff").read_bytes() for p in plan})
            self.assertEqual(len(files), paths)
            self.assertEqual(
                [k for k, v in files.items() if not v],
                ["kernel-builder/tests/tvm_ffi_dependencies.rs"],
            )
            with (
                patch.object(h, "git", side_effect=AssertionError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                h.check(revision)

    def test_unknown_version(self):
        with self.assertRaisesRegex(ValueError, "Unrecorded"):
            h.check("0" * 40)

    def test_reordered_or_changed_input(self):
        with patch.object(h, "patched", side_effect=AssertionError):
            with (
                patch.object(h, "plan", return_value=h.plan(h.NEXT)[::-1]),
                self.assertRaisesRegex(ValueError, "Changed dev patch set"),
            ):
                h.check(h.NEXT, h.DOCS)
            read = h.Path.read_bytes
            with (
                patch.object(h.Path, "read_bytes", lambda path: read(path) + b"\n"),
                self.assertRaisesRegex(ValueError, "Changed stable patch set"),
            ):
                h.check(h.STABLE, h.DOCS)

    def test_settings_and_template_hashes_are_pinned_together(self):
        self.assertEqual(h.plan(h.XPU), h.plan(h.MERGED))
        self.assertEqual(h.plan(h.LOGGING), h.plan(h.XPU))
        self.assertEqual(h.plan(h.CARDS), h.plan(h.LOGGING))
        for rev, old, new in (
            (h.XPU, "dev", "xpu"),
            (h.LOGGING, "dev", "xpu"),
            (h.CARDS, "dev", "xpu"),
            (h.MERGED, "xpu", "dev"),
        ):
            with (
                self.subTest(revision=rev),
                patch.object(h, "patched", return_value=h.DIGESTS[old][1:]),
                self.assertRaisesRegex(ValueError, "Changed inputs or result"),
            ):
                h.check(rev, h.DOCS)
            with (
                self.subTest(revision=rev),
                patch.object(h, "patched", return_value=h.DIGESTS[new][1:]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                h.check(rev, h.DOCS)

    def test_output_is_checked(self):
        with (
            patch.object(h, "patched", return_value=(h.DIGESTS["dev"][1], "changed")),
            self.assertRaisesRegex(ValueError, "Changed inputs or result"),
        ):
            h.check(h.FIRST, h.DOCS)

    def test_unsupported_paths(self):
        for name in ("a/../b", "/etc/name", "a/.git/config", "a/.", "a/..", "../a"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                h.paths({"bad": f"--- a/{name}\n+++ b/{name}\n".encode()})
        with self.assertRaises(ValueError):
            h.paths({"bad": b"--- a/a/b\n+++ b/c/d\n"})


if __name__ == "__main__":
    unittest.main()
