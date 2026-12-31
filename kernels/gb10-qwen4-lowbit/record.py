"""Measure a whole Qwen4 instance and record per-stream fingerprints and tokens."""

import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import torch
import triton

from accuracy import EOS, bits, checksum, digest, q

b = q.b
HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/lowbit"
TIMED = (32, 128)
CHECKPOINTS = (1, 32, 128)
STEPS = 128


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(741)


def environment(files):
    return {
        "model": b.MODEL,
        "revision": b.REVISION,
        "seed": 741,
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "sm": list(torch.cuda.get_device_capability(0)),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()[0],
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        **{
            k: version(k)
            for k in (
                "kernels",
                "transformers",
                "nvidia-cublas",
                "safetensors",
                "pyarrow",
            )
        },
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }


def named_environment(files):
    """Retain declared source paths even when two packages share a basename."""
    if not isinstance(files, dict) or not files:
        raise ValueError("Expected named sources")
    data = environment(())
    data["sources"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in files.items()
    }
    return data


def hardware():
    args = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw",
        "--format=csv,noheader,nounits",
    ]
    return dict(
        zip(
            ("temperature_c", "sm_mhz", "mem_mhz", "power_w"),
            subprocess.check_output(args, text=True).strip().split(", "),
        )
    )


def clock():
    torch.cuda.synchronize()
    return perf_counter_ns()


def inputs(tok):
    data = {name: q.encode(tok, prompt) for name, prompt in b.PROMPTS.items()}
    if [v.input_ids.size(1) for v in data.values()] != [49, 847]:
        raise RuntimeError("Unexpected Qwen4 tokenization")
    return data


def native(model, source, n, *, fixed=False, inspect=False):
    cfg = q.greedy(model, n)
    if fixed:
        cfg.min_new_tokens = n
    cfg.return_dict_in_generate = cfg.output_logits = True
    cfg.output_scores = inspect
    out = model.generate(**source, generation_config=cfg)
    ids = out.sequences[0, source.input_ids.size(1) :].tolist()
    logits = torch.cat(out.logits).view(len(ids), -1).float()
    if inspect:
        scores = torch.cat(out.scores).view_as(logits)
        return ids, logits, scores, out.cache
    return ids, logits


def cached(cache):
    for i, layer in enumerate(cache.layers):
        if i % 4 == 3:
            yield "keys", layer.keys
            yield "values", layer.values
            yield "groups", layer.compressed_states["indexer"]
            yield "tail", cache.get_compression_tail(i)
        else:
            for state in range(3 if i == 1 else 1):
                yield "conv", cache.get_conv_state(i, state)
            yield "recurrent", cache.get_recurrent_state(i)
            yield "length", layer.cumulative_length_linear.view(1)


def from_runner(runner, length):
    for i, layer in enumerate(runner.private.layers):
        if i in runner.prefixes:
            buf = runner.prefixes[i]
            yield (
                "keys",
                buf.read_keys(length)
                if getattr(buf, "striped", False)
                else buf.keys[:, :, :length],
            )
            yield "values", buf.values[:, :, :length]
            yield "groups", buf.groups[:, : (length + 3) // 4]
            yield "tail", buf.tail
        else:
            for state in range(3 if i == 1 else 1):
                yield "conv", runner.private.get_conv_state(i, state)
            yield "recurrent", runner.private.get_recurrent_state(i)
            yield "length", layer.cumulative_length_linear.view(1)


def cache_stamp(tensors, length):
    groups = defaultdict(list)
    for key, t in tensors:
        if key == "length" and t.item() != length:
            raise RuntimeError("Bad token counter")
        if key == "keys" and t.size(2) != length:
            raise RuntimeError("Bad K/V length")
        groups[key].append(t)
    stamps = {}
    for key, parts in groups.items():
        sha = hashlib.sha256()
        for t in parts:
            sha.update(str((list(t.shape), str(t.dtype))).encode())
            sha.update(bits(t).cpu().numpy())
        stamps[key] = {
            "tensors": len(parts),
            "elements": sum(t.numel() for t in parts),
            "sha256": sha.hexdigest(),
        }
    return stamps


def describe(ids, logits, scores, cache):
    if (
        len(ids) != STEPS
        or logits.shape != (STEPS, 248320)
        or scores.shape != logits.shape
    ):
        raise RuntimeError("Incomplete trace")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite score before EOS suppression")
    if scores.argmax(-1).tolist() != ids:
        raise RuntimeError("Unexpected greedy choice")
    return {
        "output": ids,
        "raw_sha256": checksum(logits),
        "scores_sha256": checksum(scores),
        "shape": list(logits.shape),
        "dtype": str(logits.dtype),
        "cache": cache,
    }


def trace_native(model, source):
    # Verify the library's normal greedy generate call and its actual post-processor.
    ids, logits, scores, cache = native(model, source, STEPS, fixed=True, inspect=True)
    n = source.input_ids.size(1) + STEPS - 1
    return describe(ids, logits, scores, cache_stamp(cached(cache), n))


def trace_runner(runner, source):
    ids, raw = runner.generate(source.input_ids, STEPS, fixed=True, output_logits=True)
    logits = torch.cat(raw).view(STEPS, -1).float()
    scores = logits.clone()
    scores[:, list(EOS)] = -torch.inf
    n = source.input_ids.size(1) + STEPS - 1
    if runner.length != n or int(runner.position.item()) != n:
        raise RuntimeError("Wrong final graph length")
    return describe(ids, logits, scores, cache_stamp(from_runner(runner, n), n))


def stream_runner(runner, x, n, replay=None):
    timer = b.TokenTimer()
    start = clock()
    ids, _ = runner.generate(x.input_ids, n, fixed=True, streamer=timer, replay=replay)
    end = clock()
    if len(ids) != n or len(timer.times) != n + 1:
        raise RuntimeError("Unexpected number of streamer events")
    first = timer.times[1]
    return ids, {
        "ttft_ms": (first - start) / 1e6,
        "decode_tok_s": (n - 1) * 1e9 / (timer.times[-1] - first),
        "total_ms": (end - start) / 1e6,
    }


@torch.inference_mode()
def timings(tok, generate, traces, repeats=3, replay=None, counts=TIMED):
    prompts = inputs(tok)
    cases = {
        name: {
            "prompt_tokens": x.input_ids.size(1),
            "ids_sha256": digest(x.input_ids[0].tolist()),
            "samples": [],
        }
        for name, x in prompts.items()
    }
    before = hardware()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    for i in range(-1, repeats):
        for count in counts[:: 1 if i % 2 == 0 else -1]:
            for name in list(prompts)[:: 1 if i % 2 == 0 else -1]:
                forced = None if replay is None else replay[name]["output"][:count]
                ids, sample = generate(prompts[name], count, forced)
                if (
                    ids
                    != (traces if replay is None else replay)[name]["output"][:count]
                ):
                    raise RuntimeError(f"Unstable token IDs for {name}")
                if i >= 0:
                    cases[name]["samples"].append(
                        dict(run=i, output_tokens=count, **sample)
                    )
                    print(
                        "time",
                        i,
                        name,
                        count,
                        round(sample["ttft_ms"], 1),
                        round(sample["decode_tok_s"], 2),
                        flush=True,
                    )
    return {
        "cases": cases,
        "forced": replay is not None,
        "before": before,
        "after": hardware(),
        "allocated": allocated,
        "peak": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
    }


def native_stamp(model, tok):
    return {name: trace_native(model, x) for name, x in inputs(tok).items()}


def runner_stamp(runner, tok):
    return {name: trace_runner(runner, x) for name, x in inputs(tok).items()}


def runner_quality(runner, tok):
    from accuracy import run_quality

    def generate(x, n):
        ids, logits = runner.generate(x.input_ids, n, output_logits=True)
        return ids, torch.cat(logits).reshape(len(ids), -1).float()

    return run_quality(tok, generate)
