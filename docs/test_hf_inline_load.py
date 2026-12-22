"""Mutation tests on the pinned offline load record."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_inline_load as load


class InlineLoad(unittest.TestCase):
    def test_all_scopes(self):
        data = load.ev.read(load.OUT)
        got = load.validate(data, False)
        self.assertEqual(got["logits"], 63569920)
        self.assertEqual(got["cache"], 45736000)
        self.assertEqual(got["card_logits"], 496640)
        self.assertEqual(got["scores"], got["logits"])

    def test_changed_results(self):
        base = load.ev.read(load.OUT)
        for path, value in [
            ("loads.version.forward.code.logits", "0" * 64),
            ("loads.revision.forward.short.cache.recurrent.sha256", "1" * 64),
            ("loads.revision.traces.code.scores_sha256", "2" * 64),
            ("loads.version.traces.short.raw_sha256", "3" * 64),
            ("loads.revision.traces.code.output", [0] * 128),
            (
                "loads.version.counts.code.generation.prepare",
                {"fused_delta_prepare": 30},
            ),
            ("loads.revision.counts.code.card.scan", {"delta_scan": 29}),
            ("loads.revision.counts.short.generation.scan", {"delta_scan": 1}),
            ("loads.version.pin", base["build"]),
            ("loads.revision.pin", "main"),
            ("restored.code.length", 846),
            ("files.gb10-qwen4-attention", 0),
            ("build", "-bad"),
        ]:
            d = deepcopy(base)
            parts = path.split(".")
            by = d
            for k in parts[:-1]:
                by = by[k]
            by[parts[-1]] = value
            del d["verified"]
            d["verified"] = load.ev.fingerprint(d)
            with self.subTest(path=path), self.assertRaises(ValueError):
                load.validate(d, False)


if __name__ == "__main__":
    unittest.main()
