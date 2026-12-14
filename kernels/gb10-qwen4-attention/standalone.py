"""Test the new package on an unpatched Qwen4, without the gated RMSNorm build."""

import argparse
import itertools
import os
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from alternatives import compare
from experiment import BASE, MODEL, REVISION, environment, kernel, save, setup
from verify_attention import ATTENTION, b, previous, q

MODES = ("baseline", "attention", "default")
TOKENS = 32


def load():
    root = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            allow_patterns=[
                "*.safetensors",
                "model.safetensors.index.json",
                "config.json",
                "generation_config.json",
                "tokenizer-compat/*",
            ],
        )
    )
    (b.ROOT / ".local").mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    return b.load_model(root), tok


def context(model, mode):
    if mode == "baseline":
        return nullcontext()
    if mode == "attention":
        return kernel().optimize(model, ATTENTION)
    return kernel().optimize(model, graphs=mode == "graph")


def inspect(model, inputs, expected):
    """Record calls while comparing raw logits and processed scores after generation."""
    api = kernel().integration
    cfg = q.greedy(model, TOKENS)
    cfg.min_new_tokens = TOKENS
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    targets = (
        (api.delta, "_recurrent"),
        (api.sdpa, "_decode"),
        (api.sdpa, "_parallel_tiles"),
        (api.experts, "_project"),
        (torch.cuda.CUDAGraph, "replay"),
    )
    results = {}
    for mode in (*MODES, "graph"):
        with context(model, mode), ExitStack() as stack:
            counts = Counter()
            stack.enter_context(
                patch.object(
                    api.step.decay,
                    "_make",
                    side_effect=AssertionError("unexpected coefficient rebuild"),
                )
            )
            for module, name in targets:
                fn = getattr(module, name)

                def count_calls(*args, name=name, fn=fn, counts=counts, **kwargs):
                    counts[name] += 1
                    if name == "_recurrent" and kwargs.get("coefficients") is not None:
                        counts["verified_decay"] += 1
                    return fn(*args, **kwargs)

                stack.enter_context(patch.object(module, name, count_calls))
            out = model.generate(**inputs, generation_config=cfg)
        ids = out.sequences[0, -TOKENS:].tolist()
        logits = previous.score_bits(torch.cat(out.logits))
        scores = previous.score_bits(torch.cat(out.scores))
        if mode == "baseline":
            ref_ids, ref_logits, ref_scores = ids, logits, scores
        row = {
            "ids": ids,
            "calls": counts,
            "fp32_logits": logits.numel(),
            "fp32_scores": scores.numel(),
            "different_logits": torch.count_nonzero(logits != ref_logits).item(),
            "different_scores": torch.count_nonzero(scores != ref_scores).item(),
            "matches_baseline": ids == ref_ids,
        }
        if (
            (expected is not None and ids != expected)
            or ids != ref_ids
            or row["different_logits"]
            or row["different_scores"]
        ):
            raise RuntimeError(f"Different output for {mode}")
        results[mode] = row
        del out
    return results


def startup(model, tok, cache):
    """Time a first-use example separately from the balanced, warm runs."""
    inputs = q.encode(tok, b.PROMPTS["short"])
    reference, _ = b.generate(model, inputs, TOKENS)
    rows = []
    for mode in ("baseline", "default", "default"):
        files = len(list(cache.rglob("*.cubin")))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        start = perf_counter_ns()
        with context(model, mode):
            ids, metrics = b.generate(model, inputs, TOKENS)
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        if ids != reference:
            raise RuntimeError("Startup changed the response")
        rows.append(
            {
                "mode": mode,
                "matches_baseline": True,
                "cubin_files_before": files,
                "including_context_ms": elapsed,
                "additional_peak_bytes": torch.cuda.max_memory_allocated() - initial,
                **metrics,
            }
        )
    if rows[1]["cubin_files_before"] or not rows[2]["cubin_files_before"]:
        raise RuntimeError("Expected a new Triton cache and first-use compilation")
    return rows


@torch.inference_mode()
def measure(model, tok, folder, cache):
    forwards = [(layer, vars(layer).get("forward")) for layer in model.modules()]
    history = previous.read(BASE / "generation.json")["cases"]
    report = {"environment": environment(), "cases": {}}
    report["environment"]["seed"] = 42
    report["startup"] = startup(model, tok, cache)
    print("First use", report["startup"], flush=True)
    setup(folder)
    torch.manual_seed(42)
    for name, prompt in {**b.PROMPTS, "switch": b.PROMPTS["code"] * 8}.items():
        inputs = q.encode(tok, prompt)
        expected = None
        if name == "switch":
            inputs = {k: v[:, :5118].contiguous() for k, v in inputs.items()}
        else:
            old = history[name]
            expected = old["output_token_ids"][old["pairs"][0]["baseline"]["output"]]
        audit = inspect(model, inputs, expected)
        reference = audit["baseline"]["ids"]
        # A full, uninstrumented warmup is also a fresh check after leaving graph mode.
        for mode in MODES:
            with context(model, mode):
                ids, _ = b.generate(model, inputs, TOKENS)
            if ids != reference:
                raise RuntimeError("Warmup IDs changed")
        runs = []
        for order in itertools.permutations(MODES):
            row = {"order": order}
            for mode in order:
                with context(model, mode):
                    ids, metrics = b.generate(model, inputs, TOKENS)
                if ids != reference:
                    raise RuntimeError("Timing IDs changed")
                row[mode] = {**metrics, "matches_baseline": True}
            runs.append(row)
            print(name, len(runs), flush=True)
        if any(vars(layer).get("forward") is not fn for layer, fn in forwards):
            raise RuntimeError("A forward override was retained")
        report["cases"][name] = {
            "input_tokens": inputs["input_ids"].size(1),
            "new_tokens": TOKENS,
            "audit": audit,
            "alternatives": compare(model, inputs, reference, b.generate),
            "warmup": 1,
            "runs": runs,
            "summary": previous.timing_summary(runs, MODES),
        }
        save(folder / "standalone.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model, tokenizer = load()
    # Leave the user's persistent cache untouched.
    with TemporaryDirectory() as cache, patch.dict(os.environ, TRITON_CACHE_DIR=cache):
        measure(model, tokenizer, args.output, Path(cache))
