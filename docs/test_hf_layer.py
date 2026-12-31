"""Reject incomplete Hub mapping checks without installing PyTorch or kernels."""

import copy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_layer as layer


class Demo:
    def forward(self):
        return 0


class Candidate:
    def forward(self):
        return 1


class LayerTest(unittest.TestCase):
    def setUp(self):
        self.card = SimpleNamespace(
            EXPECTED=("a" * 64, "b" * 64), LIMIT=32, CARD_INPUT=(1, 2, 3)
        )
        traces = {
            "ids": "a" * 64,
            "logits": "b" * 64,
            "scores": "c" * 64,
            "tokens": 32,
            "hidden": "d" * 64,
            "calls": 960,
            "logits_count": 32 * 248320,
            "hidden_count": 34 * 4096 * 30,
            "cache": {
                k: {"tensors": n, "elements": n, "sha256": "f" * 64}
                for k, n in layer.CACHE.items()
            },
        }
        self.data = {
            "runs": {
                k: {
                    "mapped": 0 if k == "original" else 30,
                    "trace": copy.deepcopy(traces),
                    "launches": 0 if k == "original" else 960,
                    "reference_calls": 0,
                }
                for k in layer.MODES
            },
            "version": 1,
            "layer": "RMSNormGatedGB10",
            "key": "RMSNormGated",
            "repo": "huggingface-KREW/gb10-rmsnorm-gated",
            "kernels": "0.19.1",
            "gpu": "NVIDIA GB10",
            "layers": 40,
            "gates": 30,
            "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
            "model": "Qwen/Qwen4-35B-A3B",
            "build": "8" * 40,
            "sources": {k: "d" * 64 for k in layer.SOURCES},
        }

    def audit(self, d):
        return layer.check({**d, "verified": layer.stamp(d)}, self.card)

    def test_complete(self):
        self.assertEqual(self.audit(self.data)["calls"], 960)
        with self.assertRaisesRegex(ValueError, "Changed evidence"):
            layer.check({**self.data, "verified": "old"}, self.card)

    def test_missing_or_other_layer(self):
        for key, bad in [
            ("layer", "RMSNormGated"),
            ("key", "RMSNormGatedGB10"),
            ("gates", 29),
            ("repo", "someone/else"),
            ("version", 2),
            ("build", "../"),
            ("sources", {}),
        ]:
            with self.assertRaises(ValueError):
                self.audit({**self.data, key: bad})

    def test_reject_same_ids_with_different_bits(self):
        for name in layer.MODES:
            for field in ("hidden", "logits", "scores", "cache", "tokens", "calls"):
                d = copy.deepcopy(self.data)
                value = d["runs"][name]["trace"]
                if field == "cache":
                    value["cache"]["tail"]["sha256"] = "a" * 64
                else:
                    value[field] = (
                        value[field][1:] if isinstance(value[field], str) else 99
                    )
                with self.assertRaises(ValueError):
                    self.audit(d)

    def test_dispatch_and_fallback(self):
        for k in ("reference_calls", "launches", "mapped"):
            for name in layer.MODES:
                data = copy.deepcopy(self.data)
                data["runs"][name][k] += 1
                with self.assertRaisesRegex(ValueError, "dispatch"):
                    self.audit(data)

    def test_restore_on_exception(self):
        repo = object()
        norms = [Demo(), Demo()]
        package = SimpleNamespace(layers=SimpleNamespace(RMSNormGatedGB10=Candidate))

        def apply(mod, mode, use_fallback):
            self.assertEqual(mode, "inference")
            self.assertIs(use_fallback, False)
            mod.forward = MethodType(Candidate.forward, mod)
            mod._kernel_repo = repo

        def scoped(config):
            self.assertEqual(config, {"RMSNormGated": {"cuda": repo}})
            return nullcontext()

        fake = SimpleNamespace(
            kernelize=apply,
            use_kernel_mapping=scoped,
            Mode=SimpleNamespace(INFERENCE="inference"),
        )
        with patch.dict(sys.modules, {"kernels": fake}):
            with (
                self.assertRaisesRegex(ValueError, "stop"),
                layer.mapping(norms, repo, package),
            ):
                self.assertEqual([n.forward() for n in norms], [1, 1])
                raise ValueError("stop")
            self.assertEqual([vars(n) for n in norms], [{}, {}])
            norms[0].forward = lambda: 2
            with (
                self.assertRaisesRegex(ValueError, "unmodified"),
                layer.mapping(norms, repo, package),
            ):
                pass
            self.assertEqual(norms[0].forward(), 2)


if __name__ == "__main__":
    unittest.main()
