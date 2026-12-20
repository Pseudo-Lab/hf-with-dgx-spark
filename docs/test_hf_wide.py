"""Audit the offline four-package run and reject cross-profile or modified evidence."""

import unittest
from copy import deepcopy

import check_hf_wide as wide


class Checks(unittest.TestCase):
    def test_route(self):
        trace = {
            "history": [[2, 2, 1, 0], [1023, 1023, 1023, 1022]],
            "cycles": [1],
            "paired": [],
            "groups": [],
        }
        path = wide.route(trace)
        wide.check_path(path, 1027, "wide")
        self.assertRaises(ValueError, wide.check_path, path, 1027, "base")
        for key, value in (
            ("cycles1024", 0),
            ("largest", 1025),
            ("matches", 1022),
            ("periodic_blocks", 0),
            ("verification_blocks", True),
            ("paired_steps", 3),
            ("sha256", ""),
        ):
            with self.subTest(key=key):
                self.assertRaises(
                    ValueError, wide.check_path, path | {key: value}, 1027, "wide"
                )

    def test_distinct(self):
        for mode in wide.snapshot.PINS:
            base, fast = [wide.command(mode, k) for k in ("base", "wide")]
            self.assertEqual(base[:2], ["--spark", fast[1]])
            self.assertEqual(fast[0], "--spark-1024")
            self.assertEqual(fast[1], "bf16" if mode == "bf16" else "w3")

    def test_changes(self):
        # Unit tests above also run on branches before timing records exist.
        if not (wide.OUT / "summary.json").is_file():
            self.skipTest("Run after the eight real workers are recorded")
        for mode in wide.snapshot.PINS:
            original = wide.ev.read(wide.OUT / wide.filename(mode, 1))
            wide.audit(original, wide.OUT.parent, mode, 1, False)
            for path in (
                "hub/offline",
                "hub/revision",
                "command",
                "proof/conv/output",
                "proof/struct/logits",
                "proof/prose/cache",
                "cli/total_seconds",
                "cli/path",
                "cli/settings/linked_commit_plans",
                "source",
                "until_output_ns",
                "reserved",
                "timings",
                "paths/conv/largest",
            ):
                with self.subTest(mode=mode, path=path):
                    rec = deepcopy(original)
                    node = rec
                    *parts, last = path.split("/")
                    for part in parts:
                        node = node[part]
                    node[last] = [] if last in ("command", "timings") else 0
                    rec["verified"] = wide.ev.fingerprint(
                        {k: v for k, v in rec.items() if k != "verified"}
                    )
                    self.assertRaises(
                        ValueError, wide.audit, rec, wide.OUT.parent, mode, 1, False
                    )


if __name__ == "__main__":
    unittest.main()
