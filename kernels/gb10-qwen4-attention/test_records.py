"""Exercise the report verifier using temporary copies, without PyTorch or CUDA."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import plot
import summarize as report

DATA = report.BASE / "attention"


class TestPublishedRecords(unittest.TestCase):
    def test_recompute(self):
        self.assertEqual(report.summarize(DATA), report.read(DATA / "summary.json"))
        self.assertEqual(
            plot.render(report.read(DATA / "timings.json")),
            (DATA / "latency.svg").read_text(),
        )

        self.assertEqual(
            plot.render_attention(report.read(DATA / "operators.json")),
            (DATA / "gqa.svg").read_text(),
        )

        self.assertEqual(
            plot.render_batches(
                report.read(DATA / "standalone.json"),
                report.read(DATA / "batches.json"),
            ),
            (DATA / "batch.svg").read_text(),
        )

        self.assertEqual(
            plot.render_context(report.read(DATA / "context.json")),
            (DATA / "context.svg").read_text(),
        )

    def test_detect_changes_before_writing_summary(self):
        # These fail from the raw evidence alone, even without summary.json.
        cases = (
            (
                "trace",
                ("short", "runs", "suite", "trace", "key", "different_elements"),
                1,
            ),
            ("model", ("kernel", "kernel", "dirty"), True),
            ("model", ("single", "kernel-builder", "commit"), "0" * 40),
            ("setup", ("suite", "samples_ms", 0), -1),
            ("batch_effect", ("individual", 0, "default", "different_logits"), 1),
            (
                "batch_effect",
                ("groups", "3", "mixed", "first_input_ids_sha256"),
                "changed",
            ),
            (
                "batch_effect",
                ("groups", "4", "mixed", "same_prefix", "first_changed_token"),
                1,
            ),
            (
                "batch_effect",
                ("groups", "2", "repeated", "default", "matched_ids"),
                False,
            ),
            ("batch_effect", ("groups", "8", "mixed", "ids", 0, 2), -1),
            ("operators", ("stress", 3, "keys"), 42),
            ("structured", (7, "case"), 21),
            ("standalone", ("cases", "switch", "alternatives", 0, "visible"), 1),
            ("wide", ("runs", "attention", "different_logits"), 1),
            ("samples", (1, "runs", "suite", "matches_rng"), False),
            ("timings", ("short", "runs", 0, "baseline", "total_ms"), 0.2),
            ("sustained", ("code", "runs", 0, "order", 0), "other"),
            ("quality", ("exam", "suite", "correct"), 250),
            ("exam", (0, "all_scores_equal"), False),
            ("exam", (198, "suite", "id"), -1),
            ("context", ("script_sha256",), "changed"),
            ("batch_effect", ("script_sha256",), "changed"),
            ("operators", ("stress", 3, "different_elements"), 1),
            ("operators", ("batch_stress", 0, "different_elements"), 1),
            ("operators", ("batch_attention", 0, "enabled"), False),
            ("operators", ("rejected_flash", 0, "elements"), 1),
            ("structured", (3, "suite", "text"), "changed"),
            ("long", ("code", "suite", "logits_sha256"), "changed"),
            ("long", ("code", "graph", "audit", "optimized_calls", "replay"), 0),
            (
                "standalone",
                ("cases", "switch", "alternatives", 0, "different_elements", "gb10"),
                1,
            ),
            (
                "standalone",
                ("cases", "switch", "audit", "attention", "calls", "_parallel_tiles"),
                0,
            ),
            ("batches", ("cases", "2", "audit", "default", "calls", "_recurrent"), 0),
            (
                "batches",
                ("cases", "3", "full_vocab", "attention", "different_scores"),
                1,
            ),
            (
                "batches",
                ("cases", "4", "runs", 0, "default", "matches_baseline"),
                False,
            ),
            (
                "batches",
                (
                    "cases",
                    "8",
                    "audit",
                    "default",
                    "trace",
                    "tail",
                    "different_elements",
                ),
                1,
            ),
            ("model", ("decay_layers",), 29),
            ("model", ("modes", "linear"), []),
            (
                "trace",
                (
                    "code",
                    "runs",
                    "attention",
                    "audit",
                    "optimized_calls",
                    "verified_decay",
                ),
                0,
            ),
            ("standalone", ("environment", "git"), "unrelated"),
            (
                "standalone",
                ("cases", "short", "alternatives", 0, "cudnn_available"),
                True,
            ),
            (
                "standalone",
                (
                    "cases",
                    "switch",
                    "alternatives",
                    0,
                    "different_elements",
                    "flex_triton",
                ),
                -1,
            ),
            ("operators", ("batch_blocks", 0, "elements", "compressed"), 2),
            ("operators", ("decay_timings", 0, "different_elements"), 1),
            ("operators", ("activation", "layers", 0, "compressed_different"), 1),
            ("operators", ("activation", "layers", 0, "compressed_bytes"), 42),
            ("operators", ("shared_attention", 0, "different_elements"), 1),
            ("batches", ("crossing", "8", "runs", "default", "calls", "_decode"), 70),
            (
                "batches",
                ("crossing", "3", "runs", "attention", "calls", "_parallel_tiles"),
                0,
            ),
            ("batches", ("appended", "default", "calls", "_route"), 0),
            ("batches", ("appended", "attention", "calls", "_shared"), 0),
            ("batches", ("appended", "default", "verified_cache_lengths", 1), 0),
            ("batches", ("appended", "default", "logit_sha256"), "changed"),
            (
                "batches",
                ("continuation", "audit", "attention_copy", "shared_calls"),
                80,
            ),
            (
                "batches",
                ("continuation", "runs", 2, "attention", "different_logits"),
                1,
            ),
            ("batches", ("expert_replay", "8", "distinct_experts", 7), 65),
            ("batches", ("expert_replay", "3", "speedup"), -1),
            ("context", ("prefix", 0, "cache", "elements", "compressed_key"), 0),
            ("context", ("prefix", 4, "attention", "calls", "_parallel_tiles"), 0),
            ("context", ("warmup", "default", "calls", "verified_decay"), 0),
            ("context", ("runs", 2, "default", "ids", 5), -1),
            ("context", ("runs", 0, "baseline", "logit_sha256"), "changed"),
            ("context", ("runs", 3, "cache", "different", "attention"), 1),
            ("context", ("runs", 4, "cache", "dtypes", "recurrent"), "torch.bfloat16"),
            ("context", ("runs", 1, "attention", "decode_tok_s"), 1),
            ("context", ("runs", 23, "cache", "end"), 32768),
            ("context", ("runs", 22, "order", 2), "invalid"),
            ("context", ("prefix", 3, "native_sdpa", "calls", "_recurrent"), 0),
            ("context", ("runs", 6, "native_sdpa", "different_logits"), 1),
        )
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in report.RAW:
                shutil.copyfile(DATA / name, folder / name)
            for file, keys, edit in cases:
                with self.subTest(file=file, keys=keys):
                    path = folder / (file + (".jsonl" if file == "exam" else ".json"))
                    original = path.read_bytes()
                    data = node = report.read(path)
                    for key in keys[:-1]:
                        node = node[key]
                    self.assertNotEqual(node[keys[-1]], edit)
                    node[keys[-1]] = edit
                    try:
                        if path.suffix == ".jsonl":
                            path.write_text("".join(json.dumps(r) + "\n" for r in data))
                        else:
                            path.write_text(json.dumps(data))
                        with self.assertRaises(ValueError):
                            report.summarize(folder)
                    finally:
                        path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
