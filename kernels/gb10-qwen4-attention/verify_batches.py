"""Check left-padded Qwen4 batches against the identical PyTorch batch."""

import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from experiment import environment, kernel, save, setup
from standalone import load
from verify_attention import Trace, b, previous, q

PROMPTS = [
    b.PROMPTS["short"],
    "Write a function for computing the next even number after n.",
    "아침 식사에 어울리는 차 한 가지를 소개해 줘.",
    "What is 7 + 42?",
    "빵 23개를 5명이 나눌 때 한 명당 몫과 남는 수를 구해 줘.",
    "Generate a list of the first 6 Fibonacci numbers.",
    "정렬과 해싱의 차이를 한 문단으로 요약해 줘.",
    "Write JSON containing three ascending prime numbers.",
]
BATCHES = (2, 3, 4, 8)
MODES = ("baseline", "candidate")
STEPS = 32
TRACE = 8


def pack(tokenizer, prompts):
    rows = [q.encode(tokenizer, s) for s in prompts]
    length = max(row["input_ids"].size(1) for row in rows)
    return {
        k: torch.cat(
            [
                torch.nn.functional.pad(
                    row[k],
                    (length - row[k].size(1), 0),
                    value=tokenizer.pad_token_id if k == "input_ids" else 0,
                )
                for row in rows
            ]
        )
        for k in rows[0]
    }


def context(model, mode):
    return kernel().optimize(model) if mode == "candidate" else nullcontext()


def warmup(model, inputs):
    """Compare the entire vocabulary on all 32 unforced generation steps."""
    cfg = q.greedy(model, STEPS)
    cfg.min_new_tokens = STEPS
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    for mode in MODES:
        with context(model, mode):
            out = model.generate(**inputs, generation_config=cfg)
        ids = out.sequences[:, -STEPS:].tolist()
        logits = previous.score_bits(torch.cat(out.logits))
        scores = previous.score_bits(torch.cat(out.scores))
        del out
        if mode == "baseline":
            expected, ref_logits, ref_scores = ids, logits, scores
    comparison = {
        "fp32_logits": logits.numel(),
        "fp32_scores": scores.numel(),
        "different_logits": torch.count_nonzero(logits != ref_logits).item(),
        "different_scores": torch.count_nonzero(scores != ref_scores).item(),
        "matches_baseline": ids == expected,
    }
    if (
        ids != expected
        or comparison["different_logits"]
        or comparison["different_scores"]
    ):
        raise RuntimeError(f"Warmup mismatch {comparison}")
    return expected, comparison


def compare(model, inputs, reference):
    cfg = q.greedy(model, TRACE)
    cfg.min_new_tokens = TRACE
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    trace = Trace()
    info = {}
    for mode in MODES:
        with context(model, mode), ExitStack() as stack:
            stack.enter_context(trace.watch(model, mode))
            counts = Counter()
            api = kernel().integration
            checks = import_module(api.__package__ + ".checks")
            stack.enter_context(
                patch.object(
                    checks, "_check", side_effect=AssertionError("warm calibration")
                )
            )
            for module, methods in (
                (api.sdpa, ("_decode",)),
                (api.delta, ("_recurrent",)),
                (api.conv, ("_update", "_run")),
                (api.norm, ("_norm", "_rotary")),
                (api.gates, ("_combine",)),
                (api.experts, ("_project",)),
                (api.qsa, ("_select", "_compress", "_selection_mask")),
            ):
                for name in methods:
                    fn = getattr(module, name)

                    def count_call(*args, name=name, fn=fn, counts=counts, **kw):
                        counts[name] += 1
                        return fn(*args, **kw)

                    stack.enter_context(patch.object(module, name, count_call))
            out = model.generate(**inputs, generation_config=cfg)
        detail = trace.results(mode, TRACE)
        logits = previous.score_bits(torch.cat(out.logits))
        scores = previous.score_bits(torch.cat(out.scores))
        ids = out.sequences[:, -TRACE:].tolist()
        if mode == "baseline":
            ref_logits, ref_scores = logits, scores
        meta = {
            "ids": ids,
            "calls": counts,
            "trace": detail,
            "fp32_logits": logits.numel(),
            "fp32_scores": scores.numel(),
            "different_logits": torch.count_nonzero(logits != ref_logits).item(),
            "different_scores": torch.count_nonzero(scores != ref_scores).item(),
        }
        if (
            ids != [row[:TRACE] for row in reference]
            or meta["different_logits"]
            or meta["different_scores"]
            or any(v["different_elements"] for v in detail.values())
        ):
            raise RuntimeError(f"Batch discrepancy in {mode}")
        if mode == "candidate" and (
            counts["_decode"] != 10 * (TRACE - 1)
            or counts["_recurrent"] != 30 * (TRACE - 1)
            or counts["_update"] != 30 * (TRACE - 1)
            or counts["_project"] != 80 * (TRACE - 1)
            or counts["_combine"] != 81 * TRACE
            or counts["_norm"] != 84 * TRACE
        ):
            raise RuntimeError(f"Dispatch changed {counts}")
        info[mode] = meta
        del out
    return info


def generate(model, inputs):
    cfg = q.greedy(model, STEPS)
    cfg.min_new_tokens = STEPS
    timer = b.TokenTimer()
    torch.cuda.synchronize()
    start = perf_counter_ns()
    seq = model.generate(**inputs, generation_config=cfg, streamer=timer)
    torch.cuda.synchronize()
    end = perf_counter_ns()
    if len(timer.times) != STEPS + 1:
        raise RuntimeError("Streamer length changed")
    first = timer.times[1]
    return seq[:, -STEPS:].tolist(), {
        "total_ms": (end - start) / 1e6,
        "ttft_ms": (first - start) / 1e6,
        "decode_tok_s": seq.size(0) * (STEPS - 1) * 1e9 / (timer.times[-1] - first),
    }


@torch.inference_mode()
def measure(model, tok, out):
    result = {"environment": environment(), "prompts": PROMPTS, "cases": {}}
    result["environment"]["seed"] = 42
    for size in BATCHES:
        inputs = pack(tok, PROMPTS[:size])
        expected, comparison = warmup(model, inputs)
        audit = compare(model, inputs, expected)
        runs = []
        for i in range(6):
            order = MODES if i % 2 == 0 else MODES[::-1]
            row = {"order": order}
            for mode in order:
                with context(model, mode):
                    ids, metrics = generate(model, inputs)
                if ids != expected:
                    raise RuntimeError("Timed generation changed output")
                row[mode] = {**metrics, "matches_baseline": True}
            runs.append(row)
            print("batch", size, i + 1, flush=True)
        result["cases"][str(size)] = {
            "non_padding": inputs["attention_mask"].sum(1).tolist(),
            "input_tokens": inputs["input_ids"].size(1),
            "new_tokens": STEPS,
            "full_vocab": comparison,
            "trace_steps": TRACE,
            "audit": audit,
            "ids": expected,
            "warmup": 1,
            "runs": runs,
            "summary": previous.timing_summary(runs, MODES),
        }
        save(out / "batches.json", result)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        setup(args.output)
    torch.manual_seed(42)
    measure(*load(), args.output)
