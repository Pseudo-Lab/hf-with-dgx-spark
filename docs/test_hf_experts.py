"""Offline acceptance and negative controls for a pair of private-cache traces."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_hf_experts as x


def seal(d):
    d.pop("verified", None)
    d["verified"] = x.ev.fingerprint(d)
    return d


def row(count, ids):
    return {
        "profile": "user-cache",
        "prompt_tokens": count,
        "engine": "stream",
        "draft": "mtp",
        "adaptive": True,
        "proposal_depth": 7,
        "mtp_bits": [8, 4],
        "rust_shortlist": True,
        "rust_draft": True,
        "draft_ko_prefix": 65536,
        "mtp_thresholds": [0.33, 0.60],
        "thinking": False,
        "eos": False,
        "generated_ids": list(ids),
        "matches": 87,
        "verified_proposals": 110,
        "proposals": 148,
        **x.SETTINGS,
    }


class OfflineExperts(unittest.TestCase):
    def setUp(self):
        key = "expert4"
        ref = x.ev.read(x.DATA / "expert-widths" / key / "native.json")
        stamp = "b" * 40
        cache = {
            **ref,
            "sources": {"generate.py": "5" * 64},
            "build": {k: {"kernel": {"commit": stamp}} for k in x.CONTENTS},
            "file_bytes": 1001,
            "cache": "8" * 64,
            "native": ref["verified"],
            "run": {"model": {"traces": x.ev.fingerprint(ref["traces"])}},
        }
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        folder = self.root / "expert-cache" / key
        folder.mkdir(parents=True)
        (folder / "reload.json").write_text(x.json.dumps(seal(cache)))
        folder = self.root / "expert-widths" / key
        folder.mkdir(parents=True)
        (folder / "native.json").write_text(x.json.dumps(ref))
        self.d = seal(
            {
                **{
                    k: v
                    for k, v in ref.items()
                    if k not in ("verified", "build", "sources", "traces")
                },
                "traces": copy.deepcopy(ref["traces"]),
                "inputs": {k: list(v) for k, v in x.ev.CASES.items()},
                "sources": {s.name: "3" * 64 for s in x.SCRIPTS},
                "command": "5" * 64,
                "weights": cache["cache"],
                "file_bytes": cache["file_bytes"],
                "packages": copy.deepcopy(x.CONTENTS),
                "build": stamp,
                "experiment": "7" * 40,
                "version": 1,
                "native": ref["verified"],
                "draft": dict(x.POLICY),
                "settings": dict(x.SETTINGS),
                "cli": {
                    k: row(n, t["output"])
                    for k, t in ref["traces"].items()
                    for n, _ in [x.ev.CASES[k]]
                },
            }
        )

    def rejected(self):
        with self.assertRaises(ValueError):
            x.audit(seal(self.d), self.root, "expert4", False)

    def test_reference(self):
        self.assertEqual(x.audit(self.d, self.root, "expert4", False), 45736000)

    def test_cli_id(self):
        self.d["cli"]["short"]["generated_ids"][17] ^= 1
        self.rejected()

    def test_cli_configuration(self):
        for field, value in (
            ("prompt_tokens", 848),
            ("matches", 111),
            ("verified_proposals", 0),
            ("adaptive", 1),
            ("eos", True),
            ("rust_ple", False),
            ("mtp_bits", [4, 4]),
            ("draft_ko_prefix", 32768),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                x.validate_cli(
                    {**self.d["cli"]["code"], field: value},
                    self.d["traces"]["code"]["output"],
                    847,
                )

    def test_cli_equal_logits_different_cache(self):
        self.d["traces"]["code"]["cache"]["keys"]["sha256"] = "2" * 64
        self.rejected()

    def test_cli_equal_logits_different_scores(self):
        self.d["traces"]["code"]["scores_sha256"] = "0" * 64
        self.rejected()

    def test_weight_bytes(self):
        self.d["weights"] = "0" * 64
        self.rejected()

    def test_package_hash(self):
        self.d["packages"]["gb10-qwen4-attention"][1] = "9" * 64
        self.rejected()

    def test_wrong_revision(self):
        self.d["experiment"] = "--version"
        with (
            patch.object(x.summarize, "historical") as read,
            self.assertRaises(ValueError),
        ):
            x.audit(seal(self.d), self.root, "expert4", True)
        read.assert_not_called()

    def test_merge_incomplete(self):
        del self.d["inputs"]["short"]
        self.rejected()

    def test_generated_before_model(self):
        with (
            patch.object(x.sys, "argv", ["test", "--record", "expert35"]),
            patch.object(x, "experiment") as run,
            patch.object(x.sys, "stderr"),
            self.assertRaises(SystemExit),
        ):
            x.main()
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
