"""Pinned environment, trace geometry and paired timing checks."""

import json
import math
import statistics as stats
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / "reports/qwen4-gb10/gb10-01"
VOCAB = 248320


def read(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify_environment(model, env, *, seed):
    """Detect accidental mixtures of different binaries, runners or checkpoints."""
    keys = {
        "model",
        "revision",
        "seed",
        "kernel",
        "git",
        "os",
        "arch",
        "python",
        "gpu",
        "sm",
        "driver",
        "torch",
        "torch_git",
        "cuda",
        "triton",
        "kernels",
        "transformers",
        "nvidia-cublas",
        "safetensors",
    }
    require(
        set(env) == keys
        and env["seed"] == seed
        and all(v == model[k] for k, v in env.items() if k != "seed"),
        "Environment or revision changed",
    )


def model_settings(model):
    linear = ["conv", "prefill", "recurrent"]
    indexed = ["qsa", "rope", "sdpa"]
    attention = sorted(linear + indexed)
    mix = sorted(attention + ["residual", "gates"])
    suite = sorted(mix + ["experts"])
    require(
        model["batch"] == 1
        and model["dtype"] == "bf16"
        and model["cache"] == "dynamic"
        and model["attention"] == "sdpa"
        and model["norms"] == 30
        and model["decay_layers"] == 30
        and model["seed"] == 42
        and model["cpu_threads"] == 4
        and model["modes"]
        == {
            "baseline": [],
            "single": [],
            "linear": linear,
            "indexed": indexed,
            "attention": attention,
            "mix": mix,
            "suite": suite,
            "graph": suite,
        }
        and model["stages"]
        == [
            "trace",
            "wide",
            "sample",
            "setup",
            "speed",
            "sustained",
            "quality",
            "long",
        ],
        "Model settings",
    )
    require(
        model["torch"] == "2.14.1+cu130"
        and model["torch_git"] == "5c4886908584029761b579af026dcfb627c84070"
        and model["os"] == "Linux"
        and model["arch"] == "aarch64"
        and model["kernels"] == "0.19.1"
        and model["safetensors"] == "0.8.0"
        and model["gpu"] == "NVIDIA GB10"
        and model["sm"] == [12, 1]
        and model["cuda"] == "13.0"
        and model["transformers"] == "5.27.1"
        and model["triton"] == "3.8.0"
        and model["nvidia-cublas"] == "13.1.1.3",
        "Unexpected optimized backend",
    )
    for lib in ("kernel", "single"):
        require(
            set(model[lib]) == {"kernel", "kernel-builder"}
            and all(row["dirty"] is False for row in model[lib].values())
            and model[lib]["kernel-builder"]["version"] == "0.19.1"
            and model[lib]["kernel-builder"]["commit"]
            == "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
            and len(model[lib]["kernel"]["commit"]) == 40
            and set(model[lib]["kernel"]["commit"]) <= set("0123456789abcdef"),
            "Uncommitted build or unexpected builder",
        )


def elapsed_effect(rows, before, after):
    effects = [100 * (1 - r[after]["total_ms"] / r[before]["total_ms"]) for r in rows]
    q1, median, q3 = stats.quantiles(effects, method="inclusive")
    return {
        "before": before,
        "after": after,
        "total_reduction_pct": median,
        "q1_pct": q1,
        "q3_pct": q3,
        "faster_pairs": sum(x > 0 for x in effects),
    }


def paired(rows, before, after):
    return {
        **elapsed_effect(rows, before, after),
        "decode_increase_pct": stats.median(
            100 * (r[after]["decode_tok_s"] / r[before]["decode_tok_s"] - 1)
            for r in rows
        ),
        "ttft_reduction_pct": stats.median(
            100 * (1 - r[after]["ttft_ms"] / r[before]["ttft_ms"]) for r in rows
        ),
    }


def timing_medians(case, name, names, tokens, match, batch=1):
    rows = case["runs"]
    medians = {}
    for mode in names:
        require(all(r[mode][match] for r in rows), f"Timing IDs {name} {mode}")
        for r in rows:
            sample = r[mode]
            # The final streamer event precedes return and synchronization.
            require(
                sample["decode_tok_s"] * (sample["total_ms"] - sample["ttft_ms"])
                >= 1000 * batch * (tokens - 1) - 1e-8,
                f"Decode interval {name} {mode}",
            )
        medians[mode] = {}
        for key in ("ttft_ms", "decode_tok_s", "total_ms"):
            values = [r[mode][key] for r in rows]
            require(all(math.isfinite(x) and x > 0 for x in values), key)
            value = stats.median(values)
            require(value == case["summary"][mode][key], f"Wrong median {mode} {key}")
            medians[mode][key] = value
        if mode != "baseline":
            saved = case["summary"][mode]
            comparison = paired(rows, "baseline", mode)
            require(
                saved["paired_quartiles_pct"]
                == [comparison[k] for k in ("q1_pct", "total_reduction_pct", "q3_pct")]
                and saved["faster"] == comparison["faster_pairs"]
                and saved["paired_total_reduction_pct"]
                == comparison["total_reduction_pct"],
                f"Paired timing summary {name} {mode}",
            )
    return medians


def trace_sizes(ends, batch):
    steps = batch * len(ends)
    total = batch * ends[-1]
    return {
        "linear_out": total * 2048 * 30,
        "conv_state": steps * 8192 * 4 * 30,
        "recurrent_state": steps * 32 * 128 * 128 * 30,
        "full_out": total * 2048 * 10,
        "key": batch * sum(ends) * 512 * 10,
        "value": batch * sum(ends) * 512 * 10,
        "compressed_key": batch * sum((v + 3) // 4 for v in ends) * 128 * 10,
        "tail": steps * 4 * 256 * 10,
        "selected_position": total * 2051 * 10,
        "mixed_hidden": total * 2048 * 80,
        "injection_weight": total * 4 * 80,
        "rms_gated": total * 4096 * 30,
        "ple": total * 8192,
        "mlp": total * 2048 * 40,
        "decoder": total * 8192 * 40,
        "expert_weight": total * 8 * 40,
        "expert_id": total * 8 * 40,
    }


def check_trace(trace, baseline, ends, mode="suite", *, batch=1):
    steps = len(ends)
    elements = trace_sizes(ends, batch)
    counts = {
        "linear_out": 30,
        "conv_state": 30,
        "recurrent_state": 30,
        "full_out": 10,
        "key": 10,
        "value": 10,
        "compressed_key": 10,
        "tail": 10,
        "selected_position": 10,
        "mixed_hidden": 80,
        "injection_weight": 80,
        "rms_gated": 30,
        "ple": 1,
        "mlp": 40,
        "decoder": 40,
        "expert_weight": 40,
        "expert_id": 40,
    }
    expected = {k for k in counts if mode != "graph" or not k.startswith("expert_")}
    require(
        set(trace) == expected and (mode == "graph" or set(baseline) == expected),
        f"Trace names {mode}",
    )
    for key, meta in trace.items():
        dtype = {
            "recurrent_state": "torch.float32",
            "selected_position": "torch.int32",
            "expert_id": "torch.int64",
        }.get(key, "torch.bfloat16")
        require(
            meta == baseline[key]
            and meta["dtype"] == dtype
            and meta["tensors"] == counts[key] * steps
            and meta["different_elements"] == 0
            and meta["elements"] == elements[key],
            key,
        )
