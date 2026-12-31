"""Check left-padded Qwen4 batches against the identical PyTorch batch."""

import argparse
import hashlib
import itertools
import statistics
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from experiment import as_bits, environment, kernel, save, setup
from replay_routes import replay
from standalone import MODES, context, load
from verify_attention import ATTENTION, Trace, b, previous, q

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
CROSSING = {2: 5118, 3: 3411, 4: 2558, 8: 1022}
STEPS = 32
TRACE = 8
# Cross 4-token QSA groups, 64-token DeltaNet blocks and the 512-group
# top-k budget. Mix one-token updates with appends to a populated cache.
ENDS = (
    3,
    4,
    5,
    8,
    16,
    20,
    49,
    63,
    64,
    65,
    127,
    128,
    129,
    256,
    512,
    847,
    2047,
    2048,
    2049,
    2052,
)


def pack(tokenizer, prompts, *, long_row=None):
    rows = [q.encode(tokenizer, s) for s in prompts]
    if long_row:
        encoded = q.encode(tokenizer, b.PROMPTS["code"] * 8)
        rows[0] = {k: v[:, :long_row].contiguous() for k, v in encoded.items()}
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


@contextmanager
def launches():
    """Count the actual operators outside timing. Reject any repeated preflight."""
    api = kernel().integration
    checks = import_module(api.__package__ + ".checks")
    counts = Counter()
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                checks,
                "_check",
                side_effect=AssertionError("Unexpected warm calibration"),
            )
        )
        stack.enter_context(
            patch.object(
                api.step.decay,
                "_make",
                side_effect=AssertionError("Unexpected decay initialization"),
            )
        )
        for module, methods in (
            (api.sdpa, ("_decode", "_parallel_tiles", "_shared")),
            (api.delta, ("_recurrent",)),
            (api.prefill, ("_chunk",)),
            (api.conv, ("_update", "_run")),
            (api.norm, ("_norm", "_rotary")),
            (api.gates, ("_combine",)),
            (api.gates._gate, ("run",)),
            (api.experts, ("_project", "_route")),
            (api.qsa, ("_select", "_compress", "_selection_mask")),
        ):
            for name in methods:
                fn = getattr(module, name)

                def count_call(*args, name=name, fn=fn, **kwargs):
                    counts["attention_gate" if name == "run" else name] += 1
                    if name == "_recurrent" and kwargs.get("coefficients") is not None:
                        counts["verified_decay"] += 1
                    return fn(*args, **kwargs)

                stack.enter_context(patch.object(module, name, count_call))
        yield counts


def compare(model, inputs, steps, *, trace=False, count=False):
    """Save intermediate tensors for bounded runs, logits and scores for every run."""
    cfg = q.greedy(model, steps)
    cfg.min_new_tokens = steps
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    records = Trace()
    info = {}
    for mode in MODES:
        with context(model, mode), ExitStack() as stack:
            if trace:
                stack.enter_context(records.watch(model, mode))
            calls = stack.enter_context(launches()) if count else {}
            out = model.generate(**inputs, generation_config=cfg)
        detail = records.results(mode, steps) if trace else {}
        logits = previous.score_bits(torch.cat(out.logits))
        scores = previous.score_bits(torch.cat(out.scores))
        ids = out.sequences[:, -steps:].tolist()
        del out
        if mode == "baseline":
            ref_logits, ref_scores, expected = logits, scores, ids
        meta = {
            "ids": ids,
            "calls": calls,
            "trace": detail,
            "fp32_logits": logits.numel(),
            "fp32_scores": scores.numel(),
            "different_logits": torch.count_nonzero(logits != ref_logits).item(),
            "different_scores": torch.count_nonzero(scores != ref_scores).item(),
        }
        if (
            ids != expected
            or meta["different_logits"]
            or meta["different_scores"]
            or any(v["different_elements"] for v in detail.values())
        ):
            raise RuntimeError(f"Batch discrepancy in {mode}")
        if count and mode != "baseline":
            batch, length = inputs["input_ids"].shape
            short = batch == 8 and length == CROSSING[8]
            switch = batch != 8 and length == CROSSING[batch]
            if (
                calls["_decode"] != 10 * (2 if short else steps - 1)
                or calls["_parallel_tiles"] != 10 * (steps - 3 if switch else 0)
                or calls["_recurrent"] != 30 * (steps - 1)
                or calls["_update"] != 30 * (steps - 1)
                or calls["verified_decay"] != 30 * (steps - 1)
            ):
                raise RuntimeError(f"Dispatch changed {calls}")
        info[mode] = meta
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


def appended(model, tokenizer):
    """Compare each intermediate state and every prompt logit for one chunk schedule."""
    inputs = q.encode(tokenizer, b.PROMPTS["code"] * 8)
    # In raw forward calls after generation, pass only this chunk's text
    # positions. A stale multimodal offset can have the previous batch size.
    positions = torch.arange(
        inputs["input_ids"].size(1), device=inputs["input_ids"].device
    )[None, :]
    records = Trace()
    reference = {}
    reports = {}
    for mode in MODES:
        cache = None
        start = 0
        sizes = []
        different = 0
        elements = 0
        digest = hashlib.sha256()
        with context(model, mode), records.watch(model, mode), launches() as calls:
            for end in ENDS:
                out = model(
                    position_ids=positions[:, start:end],
                    input_ids=inputs["input_ids"][:, start:end].contiguous(),
                    attention_mask=inputs["attention_mask"][:, :end],
                    cache=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = out.cache
                if len(cache.layers) != 40 or any(
                    int(cache.get_seq_length(i)) != end for i in range(40)
                ):
                    raise RuntimeError(f"Wrong cache length after {end} in {mode}")
                sizes.append(end)
                if out.logits.dtype != torch.bfloat16 or out.logits.shape != (
                    1,
                    end - start,
                    248320,
                ):
                    raise RuntimeError(f"Unexpected prompt logits at {end}")
                bits = as_bits(out.logits).contiguous().cpu()
                del out
                if mode == "baseline":
                    reference[end] = bits
                different += torch.count_nonzero(bits != reference[end]).item()
                elements += bits.numel()
                digest.update(memoryview(bits.numpy()))
                start = end
            del cache
        trace = records.results(mode, len(ENDS))
        reports[mode] = {
            "trace": trace,
            "calls": calls,
            "verified_cache_lengths": sizes,
            "bf16_logits": elements,
            "logit_sha256": digest.hexdigest(),
            "different_logits": different,
        }
        if different or any(meta["different_elements"] for meta in trace.values()):
            raise RuntimeError(f"Appended prompt differed for {mode}")
    return reports


@torch.inference_mode()
def append_timings(model, tokenizer):
    """Teacher-forced continuations reuse only the cache built in the same mode."""
    inputs = q.encode(tokenizer, b.PROMPTS["code"] * 8)
    # In raw forward calls after generation, pass only this chunk's text
    # positions. A stale multimodal offset can have the previous batch size.
    positions = torch.arange(
        inputs["input_ids"].size(1), device=inputs["input_ids"].device
    )[None, :]
    modes = ("baseline", "attention_copy", "attention")
    initial, width, iterations = 1799, 4, 8
    reference = None
    api = kernel()

    def run(mode, count=False):
        nonlocal reference
        scope = (
            api.optimize(model, ATTENTION - {"sdpa"})
            if mode == "attention_copy"
            else context(model, mode)
        )
        with scope:
            out = model(
                position_ids=positions[:, :initial],
                input_ids=inputs["input_ids"][:, :initial],
                attention_mask=inputs["attention_mask"][:, :initial],
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
            cache = out.cache
            del out
            logits = []

            def append():
                nonlocal cache
                for i in range(iterations):
                    start = initial + i * width
                    result = model(
                        position_ids=positions[:, start : start + width],
                        input_ids=inputs["input_ids"][:, start : start + width],
                        attention_mask=inputs["attention_mask"][:, : start + width],
                        cache=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    cache = result.cache
                    logits.append(result.logits)

            if count:
                module = api.integration.sdpa
                with patch.object(module, "_shared", wraps=module._shared) as probe:
                    append()
                calls = probe.call_count
                if calls != (10 * iterations if mode == "attention" else 0):
                    raise RuntimeError(
                        f"Continuation used {calls} shared KV calls in {mode}"
                    )
            else:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                append()
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1e6
        if int(cache.get_seq_length()) != initial + iterations * width:
            raise RuntimeError("Unexpected continuation length")
        bits = as_bits(torch.cat(logits, 1)).cpu()
        if bits.dtype != torch.int16 or bits.shape != (1, width * iterations, 248320):
            raise RuntimeError("Continuation logit signature")
        if reference is None:
            reference = bits
        if not torch.equal(bits, reference):
            raise RuntimeError(f"Continuation output changed in {mode}")
        return ({"shared_calls": calls} if count else {"total_ms": elapsed}) | {
            "bf16_logits": bits.numel(),
            "different_logits": 0,
        }

    audit = {mode: run(mode, True) for mode in modes}
    rows = []
    for order in itertools.permutations(modes):
        rows.append({"order": order, **{mode: run(mode) for mode in order}})
        print("append", len(rows), flush=True)
    return {
        "prefix": initial,
        "width": width,
        "steps": iterations,
        "audit": audit,
        "runs": rows,
        "reference_sha256": hashlib.sha256(memoryview(reference.numpy())).hexdigest(),
        "median_ms": {
            mode: statistics.median(r[mode]["total_ms"] for r in rows) for mode in modes
        },
    }


@torch.inference_mode()
def measure(model, tok, out):
    result = {"environment": environment(), "prompts": PROMPTS, "cases": {}}
    result["environment"]["seed"] = 42
    for size in BATCHES:
        inputs = pack(tok, PROMPTS[:size])
        comparison = compare(model, inputs, STEPS)
        expected = comparison["baseline"]["ids"]
        audit = compare(model, inputs, TRACE, trace=True, count=True)
        if audit["baseline"]["ids"] != [seq[:TRACE] for seq in expected]:
            raise RuntimeError("Trace changed tokens")
        runs = []
        for i, order in enumerate(itertools.permutations(MODES)):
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

    # Each prompt crosses a grid or dispatch boundary after two decode steps.
    result["crossing"] = {}
    for size, length in CROSSING.items():
        inputs = pack(tok, PROMPTS[:size], long_row=length)
        result["crossing"][str(size)] = {
            "input_tokens": inputs["input_ids"].size(1),
            "non_padding": inputs["attention_mask"].sum(1).tolist(),
            "new_tokens": TRACE,
            "runs": compare(model, inputs, TRACE, count=True),
        }
        save(out / "batches.json", result)
        print("crossing", size, length, flush=True)
        torch.cuda.empty_cache()

    result["appended"] = appended(model, tok)
    save(out / "batches.json", result)
    print("Appended prompt", ENDS[-1], flush=True)
    result["continuation"] = append_timings(model, tok)
    result["expert_replay"] = {}
    for size in BATCHES:
        result["expert_replay"][str(size)] = replay(model, pack(tok, PROMPTS[:size]))
        print(
            "Route replay",
            size,
            round(result["expert_replay"][str(size)]["speedup"], 3),
            flush=True,
        )
        save(out / "batches.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        setup(args.output)
    torch.manual_seed(42)
    measure(*load(), args.output)
