"""Cross the large GQA scan boundary and compare independent 32K Qwen4 caches."""

import argparse
import hashlib
import itertools
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import torch

from experiment import as_bits, differences, environment, kernel, save, setup
from standalone import context, load
from verify_attention import ATTENTION, b, q
from verify_batches import launches

# At 16,385 keys the long kernel increases its maximum scan width.
PREFIX = (8192, 16382, 16383, 16384, 16385, 24576, 32768)
MODES = ("baseline", "native_sdpa", "attention", "default")
WARMUP = 8
BLOCK = 32


def schedule():
    """Each consecutive group of four uses each mode once at every position."""
    for block, tail in enumerate(itertools.permutations(range(1, 4))):
        for offset in range(4):
            yield tuple(MODES[(j + offset + block) % 4] for j in (0, *tail))


def scope(model, mode):
    if mode == "native_sdpa":
        # Keep all other attention features and leave SDPA in PyTorch.
        return kernel().optimize(model, ATTENTION - {"sdpa"})
    return context(model, mode)


@dataclass
class Stream:
    cache: object = None
    predicted: torch.Tensor | None = None
    length: int = 0


def cached_values(cache):
    for i, layer in enumerate(cache.layers):
        if i % 4 == 3:
            yield "key", layer.keys
            yield "value", layer.values
            yield "compressed_key", layer.compressed_states["indexer"]
            yield "tail", cache.get_compression_tail(i)
        else:
            yield "conv", cache.get_conv_state(i)
            yield "recurrent", cache.get_recurrent_state(i)
            if i == 1:
                yield "ple_conv", cache.get_conv_state(i, state_idx=1)
                yield "ple_context", cache.get_conv_state(i, state_idx=2)


def check_caches(streams, end):
    """Read only after all four trajectories have reached the same position."""
    for state in streams.values():
        cache = state.cache
        if (
            state.length != end
            or len(cache.layers) != 40
            or any(int(cache.get_seq_length(i)) != end for i in range(40))
        ):
            raise RuntimeError(f"Wrong cache length at {end}")
    elements, tensors = Counter(), Counter()
    dtypes = {}
    bad = {m: torch.zeros((), device="cuda", dtype=torch.int64) for m in MODES[1:]}
    for (key, ref), *others in zip(
        *(cached_values(streams[m].cache) for m in MODES), strict=True
    ):
        elements[key] += ref.numel()
        tensors[key] += 1
        dtypes[key] = str(ref.dtype)
        pointers = {ref.data_ptr(), *(v.data_ptr() for _, v in others)}
        for mode, (kind, other) in zip(MODES[1:], others, strict=True):
            if kind != key or len(pointers) != len(MODES):
                raise RuntimeError("Expected independent, corresponding cache tensors")
            bad[mode].add_(differences(ref, other))
    delta = {m: v.item() for m, v in bad.items()}
    if any(delta.values()):
        raise RuntimeError(f"Cache discrepancy at {end}: {delta}")
    return {
        "end": end,
        "layers": 40,
        "elements": elements,
        "tensors": tensors,
        "dtypes": dtypes,
        "different": delta,
    }


def advance(model, state, ids, positions, mask):
    start = state.length
    end = start + ids.size(1)
    out = model(
        input_ids=ids,
        position_ids=positions[:, start:end],
        attention_mask=mask[:, :end],
        cache=state.cache,
        return_dict=True,
        use_cache=True,
        logits_to_keep=1,
    )
    state.cache = out.cache
    state.length = end
    logits = out.logits[:, -1]
    state.predicted = logits.argmax(-1, keepdim=True)
    return logits, state.predicted


@torch.inference_mode()
def measure(model, tok, dest):
    source = q.encode(tok, b.PROMPTS["code"] * 48)["input_ids"][:, : PREFIX[-1]]
    if source.size(1) != PREFIX[-1]:
        raise RuntimeError("Prompt too short")
    orders = list(schedule())
    total = PREFIX[-1] + WARMUP + len(orders) * BLOCK
    positions = torch.arange(total, device=source.device)[None, :]
    mask = torch.ones_like(positions)
    streams = {m: Stream() for m in MODES}
    report = {
        "environment": environment(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prefix": [],
        "runs": [],
        "input_ids_sha256": hashlib.sha256(
            memoryview(source.cpu().numpy())
        ).hexdigest(),
    }
    report["environment"]["seed"] = 42

    def group(order, end, steps, *, prompt=False, timed=False):
        row = {"order": order, "steps": steps}
        for mode in order:
            state = streams[mode]
            scores, ids = [], []
            with (
                scope(model, mode),
                nullcontext({}) if timed else launches() as count,
            ):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                for _ in range(steps):
                    tokens = (
                        source[:, state.length : end] if prompt else state.predicted
                    )
                    logits, prediction = advance(model, state, tokens, positions, mask)
                    scores.append(logits)
                    ids.append(prediction)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1e6
            scores = torch.cat(scores)
            if scores.dtype != torch.bfloat16 or scores.shape != (steps, 248320):
                raise RuntimeError("Expected BF16 logits for each prediction")
            # Save no outputs in the model. Each stream consumes its own argmax.
            row[mode] = {
                "ids": torch.cat(ids, 1)[0].tolist(),
                "logit_sha256": hashlib.sha256(
                    memoryview(as_bits(scores).cpu().numpy())
                ).hexdigest(),
                "bf16_logits": scores.numel(),
                "calls": count,
                "_scores": scores,
            }
            if timed:
                row[mode].update(total_ms=elapsed, decode_tok_s=1000 * steps / elapsed)
        ref = row["baseline"]
        reference = ref["_scores"]
        for mode in MODES:
            data = row[mode]
            data["different_logits"] = differences(
                reference, data.pop("_scores")
            ).item()
            if data["different_logits"] or ref["ids"] != data["ids"]:
                raise RuntimeError(f"Different prediction for {mode} at {end}")
        row["cache"] = check_caches(streams, end)
        print(
            "context",
            end,
            steps,
            [round(row[m]["total_ms"], 1) for m in MODES] if timed else "audit",
            flush=True,
        )
        return row

    for end in PREFIX:
        report["prefix"].append(group(MODES, end, 1, prompt=True))
        save(dest / "context.json", report)
    torch.cuda.empty_cache()
    end = PREFIX[-1] + WARMUP
    report["warmup"] = group(MODES, end, WARMUP)
    save(dest / "context.json", report)
    for order in orders:
        end += BLOCK
        report["runs"].append(group(order, end, BLOCK, timed=True))
        save(dest / "context.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        setup(args.output)
    torch.manual_seed(42)
    measure(*load(), args.output)
