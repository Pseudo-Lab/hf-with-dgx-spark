"""Compare two forwards on one full, unquantized Qwen4 checkpoint."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import kernels
import torch
import transformers
import triton
from huggingface_hub import snapshot_download
from transformers import (
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessor,
    Qwen4MoeForConditionalGeneration,
)

from check_qwen4 import MODEL, REVISION, ROOT

OP = ROOT / "torch-ext/gb10_rmsnorm_gated/op.py"
PROMPTS = {
    "short": "배치 크기가 1인 언어 모델에서 프리필과 디코딩의 차이를 한국어로 자세히 설명해 주세요.",
    "code": "아래 코드를 읽고, GPU에서 어떤 조건에 따라 실행 경로가 달라지는지 한국어로 자세히 설명해 주세요.\n\n"
    + OP.read_text(),
}
MODES = ("baseline", "triton")


def load_model(checkpoint):
    # Load all 40 decoder blocks via Transformers, including its standard
    # concatenation of the 128 n-gram shards in numerical order.
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="sdpa",
        experts_implementation="auto",
    )
    if any(info.values()):
        raise RuntimeError(f"Checkpoint did not load cleanly: {info}")

    # GB10 shares CPU and GPU memory. Keep the full BF16 table file-backed so
    # the OS can reclaim unused pages. Qwen4 explicitly supports a CPU lookup.
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    shape = table.weight.shape
    # Other validation entry points also call load_model in clean checkouts.
    staging = ROOT / ".local"
    staging.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging) as tmp:
        path = Path(tmp) / "ngram.bf16"
        with path.open("wb") as file:
            table.weight.detach().view(torch.uint8).numpy().tofile(file)
            file.flush()
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        # Exclude just this parameter from .cuda(). The mapping remains valid
        # on Linux after the temporary file is unlinked.
        table.weight = None
        # Stage one tensor at a time. Direct CUDA reads of cold safetensors
        # mappings on GB10 can stall on each page fault during model loading.
        model._apply(lambda t: t.clone().cuda())
        weight = torch.from_file(str(path), size=shape.numel(), dtype=torch.bfloat16)
        table.weight = torch.nn.Parameter(weight.view(shape), requires_grad=False)

    if any(
        p.device.type != "cuda" for p in model.parameters() if p is not table.weight
    ):
        raise RuntimeError("Expected only the n-gram table on CPU")
    return model.eval()


def bind_forwards(model):
    layers = model.model.language_model.layers
    norms = [
        block.linear_attn.norm for block in layers if hasattr(block, "linear_attn")
    ]
    if len(layers) != 40 or len(norms) != 30:
        raise RuntimeError("Expected 40 decoder blocks with 30 gated norms")
    original = [norm.forward for norm in norms]
    repo = kernels.LocalLayerRepository(ROOT / "build", layer_name="RMSNormGated")
    with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
        for norm in norms:
            kernels.kernelize(norm, mode=kernels.Mode.INFERENCE, use_fallback=False)
    fused = [norm.forward for norm in norms]
    if any(a == b for a, b in zip(original, fused)):
        raise RuntimeError("Some gated norms were not replaced")

    def select(mode):
        for norm, fn in zip(norms, {"baseline": original, "triton": fused}[mode]):
            norm.forward = fn

    return select, len(norms)


class TokenTimer:
    """Transformers streams the prompt first, then one CPU token per step."""

    def __init__(self):
        self.times = []

    def put(self, value):
        self.times.append(perf_counter_ns())

    def end(self):
        pass


class ReplayTokens(LogitsProcessor):
    """Force a known sequence after computing the full logits at each step."""

    def __init__(self, prompt_length, ids, predictions=None):
        self.prompt_length = prompt_length
        self.ids = ids
        self.predictions = predictions

    def __call__(self, input_ids, scores):
        token = self.ids[input_ids.shape[-1] - self.prompt_length]
        if self.predictions is not None:
            # Inspect each path's own top choice only during untimed warmup.
            self.predictions.append(scores.argmax(dim=-1).item())
        scores.fill_(-torch.inf)
        scores[:, token] = 0
        return scores


def replay_sequences(path, count):
    source = json.loads(path.read_bytes())
    if (
        source["model"] != MODEL
        or source["revision"] != REVISION
        or source["new_tokens"] != count
        or source["generation"] != "greedy, fixed length"
    ):
        raise ValueError("Replay requires a matching greedy generation report")
    result = {}
    for name, prompt in PROMPTS.items():
        case = source["cases"][name]
        idx = case["pairs"][0]["baseline"]["output"]
        ids = case["output_token_ids"][idx]
        if (
            case["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest()
            or len(ids) != count
            or not all(type(token) is int and token >= 0 for token in ids)
        ):
            raise ValueError(f"Invalid prompt or tokens for {name}")
        result[name] = ids
    return result


def generate(model, inputs, count, replay=None, predictions=None):
    config = GenerationConfig(
        do_sample=False,
        min_new_tokens=count,
        max_new_tokens=count,
        use_cache=True,
        cache_implementation="dynamic",
        disable_compile=True,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )
    options = {}
    if replay is not None:
        options["logits_processor"] = [
            ReplayTokens(inputs["input_ids"].shape[1], replay, predictions)
        ]
    timer = TokenTimer()
    torch.cuda.synchronize()
    start = perf_counter_ns()
    output = model.generate(
        **inputs, generation_config=config, streamer=timer, **options
    )
    torch.cuda.synchronize()
    end = perf_counter_ns()
    ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    if len(ids) != count or len(timer.times) != count + 1:
        raise RuntimeError("Unexpected number of generated tokens or streamer events")
    if replay is not None and ids != replay[:count]:
        raise RuntimeError("Generated IDs do not match the requested replay")
    first = timer.times[1]
    return ids, {
        "ttft_ms": (first - start) / 1e6,
        "decode_tok_s": (count - 1) * 1e9 / (timer.times[-1] - first),
        "total_ms": (end - start) / 1e6,
    }


def summarize(pairs):
    medians = {
        mode: {
            metric: statistics.median(pair[mode][metric] for pair in pairs)
            for metric in ("ttft_ms", "decode_tok_s", "total_ms")
        }
        for mode in MODES
    }
    reductions = [
        100 * (1 - p["triton"]["total_ms"] / p["baseline"]["total_ms"]) for p in pairs
    ]
    q1, median, q3 = statistics.quantiles(reductions, n=4, method="inclusive")
    medians["paired_total_reduction_pct"] = median
    medians["paired_total_q1_q3_pct"] = [q1, q3]
    medians["triton_faster_pairs"] = sum(change > 0 for change in reductions)
    medians["identical_pairs"] = sum(
        p["triton"]["output"] == p["baseline"]["output"] for p in pairs
    )
    return medians


def benchmark(model, tokenizer, prompt, select, norm_count, args, replay=None):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    # Probe the prefill and one decode step. Do not instrument timed runs.
    jit = kernels.get_local_kernel(ROOT / "build").op._gated_rms
    probes = {}
    predictions = {mode: [] for mode in MODES} if replay is not None else {}
    for mode in MODES:
        select(mode)
        with patch.object(jit, "run", wraps=jit.run) as launch:
            generate(model, inputs, 2, replay)
        probes[mode] = launch.call_count
        if launch.call_count != (0 if mode == "baseline" else 2 * norm_count):
            raise RuntimeError(f"Unexpected Triton dispatch count: {probes}")
        generate(model, inputs, args.tokens, replay, predictions.get(mode))

    pairs, outputs = [], []
    for i in range(args.pairs):
        order = MODES if i % 2 == 0 else MODES[::-1]
        pair = {"order": list(order)}
        for mode in order:
            select(mode)
            ids, sample = generate(model, inputs, args.tokens, replay)
            if ids not in outputs:
                outputs.append(ids)
            sample["output"] = outputs.index(ids)
            pair[mode] = sample
        pairs.append(pair)
        print(f"pair {i + 1}/{args.pairs}: {pair}", file=sys.stderr, flush=True)
    return {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "input_tokens": inputs["input_ids"].shape[1],
        "probe_launches": probes,
        **({"warmup_unforced_top1": predictions} if predictions else {}),
        "output_token_ids": outputs,
        "summary": summarize(pairs),
        "pairs": pairs,
    }


def load_runtime():
    if torch.cuda.get_device_capability(0) != (12, 1):
        raise RuntimeError("Expected compute capability 12.1")
    if OP.read_bytes() != (ROOT / "build/torch-cuda/op.py").read_bytes():
        raise RuntimeError("Rebuild the kernel after changing op.py")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    checkpoint = Path(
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
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint / "tokenizer-compat", local_files_only=True
    )
    if len(list(checkpoint.glob("model-*.safetensors"))) != 33:
        raise FileNotFoundError("Download all 33 Qwen4 BF16 shards before benchmarking")
    model = load_model(checkpoint)
    select, norm_count = bind_forwards(model)
    return model, tokenizer, select, norm_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Force the first baseline output in a generation JSON",
    )
    args = parser.parse_args()
    if args.tokens < 2 or args.pairs < 2 or args.pairs % 2:
        parser.error("Use >=2 tokens and a positive even number of pairs")
    replay = replay_sequences(args.replay, args.tokens) if args.replay else {}
    model, tokenizer, select, norm_count = load_runtime()
    report = {
        "model": MODEL,
        "revision": REVISION,
        "class": type(model).__name__,
        "kernel": json.loads((ROOT / "build/torch-cuda/metadata.json").read_text())[
            "provenance"
        ],
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "gpu": torch.cuda.get_device_name(0),
        "os": platform.system(),
        "arch": platform.machine(),
        "sm": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "kernels": kernels.__version__,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "dtype": str(model.dtype),
        "params_by_device": {
            dev: sum(p.numel() for p in model.parameters() if p.device.type == dev)
            for dev in ("cpu", "cuda")
        },
        "attention": model.config.text_config._attn_implementation,
        "experts": model.config.text_config._experts_implementation,
        "decoder_blocks": len(model.model.language_model.layers),
        "gated_norms": norm_count,
        "batch": 1,
        "cache": "dynamic",
        "generation": "greedy, fixed length",
        "tokenizer": "tokenizer-compat",
        "enable_thinking": False,
        "seed": 42,
        "cpu_threads": torch.get_num_threads(),
        "new_tokens": args.tokens,
        "warmup_per_mode": 1,
        "pairs_per_prompt": args.pairs,
        "cases": {},
    }
    if args.replay:
        report["generation"] = "fixed baseline token replay"
        report["source_sha256"] = hashlib.sha256(args.replay.read_bytes()).hexdigest()
    print(report, file=sys.stderr, flush=True)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for name, prompt in PROMPTS.items():
            result = benchmark(
                model, tokenizer, prompt, select, norm_count, args, replay.get(name)
            )
            print(name, result["summary"], file=sys.stderr, flush=True)
            report["cases"][name] = result
    report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
